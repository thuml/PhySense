import numpy as np
import time, os
import torch

from torch.utils.data.distributed import DistributedSampler

from torch_geometric.loader import DataLoader
from tqdm import tqdm

from typing import Tuple
from sklearn.neighbors import KDTree


@torch.no_grad()
def project_to_tangent_plane(xyz: torch.Tensor,
                             kdt: KDTree,
                             surf_pts_np,
                             k: int = 16) -> torch.Tensor:
    dev = xyz.device
    dtype = xyz.dtype
    xyz_np = xyz.detach().cpu().numpy()
    k = max(3, min(int(k), len(surf_pts_np)))
    _, idx = kdt.query(xyz_np, k=k)

    projected = []
    for query, neighbor_idx in zip(xyz_np, idx):
        neighbors = surf_pts_np[neighbor_idx]
        center = neighbors.mean(axis=0)
        centered = neighbors - center
        cov = centered.T @ centered / max(k - 1, 1)
        _, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0]
        projected.append(query - np.dot(query - center, normal) * normal)

    projected_np = np.asarray(projected, dtype=surf_pts_np.dtype)
    return torch.as_tensor(projected_np, device=dev, dtype=dtype)


@torch.no_grad()
def apply_tangent_plane_projection(model,
                                   kdt: KDTree,
                                   surf_pts_np,
                                   hparams,
                                   step: int) -> None:
    interval = max(1, int(hparams.get("projection_interval", 1)))
    if step % interval != 0:
        return

    xyz = model.module.xyz_sens
    projected_xyz = project_to_tangent_plane(
        xyz,
        kdt,
        surf_pts_np,
        k=int(hparams.get("projection_k", 16)),
    )
    blend = min(max(float(hparams.get("projection_blend", 0.5)), 0.0), 1.0)
    xyz.copy_(xyz * (1.0 - blend) + projected_xyz * blend)


@torch.no_grad()
def sensor_surface_distance_stats(xyz: torch.Tensor,
                                  kdt: KDTree) -> Tuple[float, float]:
    xyz_np = xyz.detach().cpu().numpy()
    dist, _ = kdt.query(xyz_np, k=1)
    return float(dist.mean()), float(dist.max())


def build_checkpoint_name(hparams, epoch: int = None) -> str:
    run_tag = hparams.get("run_tag", "tangent_plane_final")
    lr = hparams["lr"]
    sensor_lr = hparams.get("sensor_lr", lr)
    k = hparams.get("projection_k", 16)
    interval = hparams.get("projection_interval", 1)
    blend = hparams.get("projection_blend", 0.5)
    seed = hparams["seed"]
    epochs = hparams["nb_epochs"] if epoch is None else epoch
    return (
        f"model_ep{epochs}_{run_tag}_mode-tangent_plane_lr-{lr}_"
        f"sensorlr-{sensor_lr}_k-{k}_int-{interval}_blend-{blend}_seed{seed}.pth"
    )

def get_nb_trainable_params(model):
    '''
    Return the number of trainable parameters
    '''
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    return sum([np.prod(p.size()) for p in model_parameters])


def train(device, model, model_name, train_loader, optimizer, scheduler, kdt, surf_pts_np, hparams, reg=1, lr=1):
    model.train()

    total_loss = []
    step = 0
    
    # with torch.no_grad():
    for cfd_data in tqdm(train_loader):
        step += 1
        
        cfd_data = cfd_data[0]

        
        cfd_data = cfd_data.to(device)
        optimizer.zero_grad()
        
        loss = model(cfd_data)

        
        loss.backward()
        optimizer.step()
        apply_tangent_plane_projection(model, kdt, surf_pts_np, hparams, step)
        
        total_loss.append(loss.item())

    scheduler.step()

    return np.mean(total_loss)


def main(local_rank, device, train_dataset, val_dataset, Net, model_name, hparams, path, reg=1, val_iter=1, coef_norm=[], ):
    
    sampler = DistributedSampler(train_dataset)
    train_loader = DataLoader(train_dataset, batch_size=hparams['batch_size'], shuffle=False, drop_last=True, sampler=sampler)
        
    model = Net.to(device)
    
    
    pos = train_dataset.get(0).pos
    if not hasattr(model.module, "xyz_sens"):
        raise AttributeError("model.module.xyz_sens must be initialized before walk training.")

    car_pts_np = pos.cpu().numpy()           
    kdt = KDTree(car_pts_np, leaf_size=512) 

    lr = hparams['lr']
    lr_main = 0
    sensor_lr = hparams.get('sensor_lr', lr)
    print(lr, lr_main, sensor_lr)
    
    sensor_pos_group = {
        'params'        : [model.module.xyz_sens],  # ★
        'lr'            : sensor_lr,
        'weight_decay'  : 0.0                                          
    }
    other_parameters = [p for p in model.module.parameters()
                        if p is not model.module.xyz_sens]

    main_group = {
        'params'        : other_parameters,
        'lr'            : lr_main,
        'weight_decay'  : 1e-4
    }

    # -------------------------------------------------------------
    optimizer = torch.optim.Adam([sensor_pos_group, main_group])
    
    
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=5)
    
    
    start = time.time()

    train_loss, val_loss = 1e5, 1e5
    # pbar_train = tqdm(range(hparams['nb_epochs']), position=0)
    for epoch in range(hparams['nb_epochs']):

        train_loader.sampler.set_epoch(epoch)
        train_loss = train(device, model, model_name, train_loader, optimizer, lr_scheduler, kdt, car_pts_np, hparams, reg=reg, lr=lr)
    
        print(f"epoch:{epoch}, loss:{train_loss}")
            
        current_epoch = epoch + 1
        should_save = current_epoch % hparams['save_freq'] == 0 or current_epoch == hparams['nb_epochs']
        if should_save:
            if local_rank == 0:
                ckpt_path = path + os.sep + build_checkpoint_name(hparams, current_epoch)
                torch.save(model.module.state_dict(), ckpt_path)
                print(f"checkpoint:{ckpt_path}")

    if local_rank == 0:
        mean_dist, max_dist = sensor_surface_distance_stats(model.module.xyz_sens, kdt)
        print(f"sensor_surface_distance_mean:{mean_dist}")
        print(f"sensor_surface_distance_max:{max_dist}")

    end = time.time()
    time_elapsed = end - start
    params_model = float(get_nb_trainable_params(model))
    print('Number of parameters:', params_model)
    print('Time elapsed: {0:.2f} seconds'.format(time_elapsed))


    return model
