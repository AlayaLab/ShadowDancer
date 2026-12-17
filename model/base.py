from torch import nn
import torch


class BaseModel(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self._initialize_models(args, device)

        self.device = device
        self.args = args
        self.dtype = torch.bfloat16 if args.mixed_precision else torch.float32
        if hasattr(args, "denoising_step_list"):
            self.denoising_step_list = torch.tensor(args.denoising_step_list, dtype=torch.long)
            if getattr(args, "warp_denoising_step", False):
                timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
                self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

    def _initialize_models(self, args, device):
        raise NotImplementedError

    def _get_timestep(
            self,
            min_timestep: int,
            max_timestep: int,
            batch_size: int,
            num_frame: int,
            num_frame_per_block: int,
            uniform_timestep: bool = False
    ) -> torch.Tensor:
        if uniform_timestep:
            timestep = torch.randint(
                min_timestep,
                max_timestep,
                [batch_size, 1],
                device=self.device,
                dtype=torch.long
            ).repeat(1, num_frame)
            return timestep
        timestep = torch.randint(
            min_timestep,
            max_timestep,
            [batch_size, num_frame],
            device=self.device,
            dtype=torch.long
        )
        if getattr(self, "independent_first_frame", False):
            timestep_from_second = timestep[:, 1:]
            timestep_from_second = timestep_from_second.reshape(
                timestep_from_second.shape[0], -1, num_frame_per_block)
            timestep_from_second[:, :, 1:] = timestep_from_second[:, :, 0:1]
            timestep_from_second = timestep_from_second.reshape(
                timestep_from_second.shape[0], -1)
            timestep = torch.cat([timestep[:, 0:1], timestep_from_second], dim=1)
        else:
            timestep = timestep.reshape(
                timestep.shape[0], -1, num_frame_per_block)
            timestep[:, :, 1:] = timestep[:, :, 0:1]
            timestep = timestep.reshape(timestep.shape[0], -1)
        return timestep
