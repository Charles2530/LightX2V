"""Autograd-capable HunyuanVideo 1.5 T2V adapter for the common DMD trainer."""

import torch
from diffusers import AutoencoderKLHunyuanVideo15, HunyuanVideo15Pipeline, HunyuanVideo15Transformer3DModel

from lightx2v_train.model_capabilities import DistributionMatchingCapability, DistributionMatchingProfile
from lightx2v_train.model_zoo.base import BaseModel
from lightx2v_train.model_zoo.wan.capability_adapters.wan_distribution_matching_capability import WanDistributionMatchingCapability
from lightx2v_train.runtime.backend import get_backend
from lightx2v_train.runtime.fsdp import fsdp2_enabled
from lightx2v_train.utils.registry import MODEL_REGISTER


class HunyuanVideo15DistributionMatchingCapability(WanDistributionMatchingCapability):
    """Reuse video latent geometry, with Hunyuan's two text-condition streams."""

    @property
    def profile(self):
        return DistributionMatchingProfile(supported_training_methods=frozenset({"dmd"}))

    @property
    def default_negative_prompt(self):
        return self.model.unconditional_prompt

    @property
    def default_lora_target_modules(self):
        return ("to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj",
                "add_v_proj", "to_add_out", "ff.net.0.proj", "ff.net.2",
                "ff_context.net.0.proj", "ff_context.net.2")

    def prepare_cached_condition(self, condition):
        keys = self.model.condition_keys
        missing = set(keys) - condition.keys()
        if missing:
            raise KeyError(f"HunyuanVideo 1.5 cached condition missing {sorted(missing)}")
        return {key: condition[key].to(device=self.device, dtype=(
            torch.bool if "mask" in key else self.model.running_dtype)) for key in keys}


@MODEL_REGISTER("hunyuan_video_1_5")
class HunyuanVideo15Model(BaseModel):
    default_unconditional_prompt = ""
    condition_keys = ("encoder_hidden_states", "encoder_attention_mask",
                      "encoder_hidden_states_2", "encoder_attention_mask_2")

    def register_capabilities(self):
        super().register_capabilities()
        self.capabilities.register(DistributionMatchingCapability, HunyuanVideo15DistributionMatchingCapability(self))

    def load_components(self, *, load_transformer, load_vae, load_condition_encoder):
        path = self.config["model"]["pretrained_model_name_or_path"]
        self.vae_config = AutoencoderKLHunyuanVideo15.load_config(path, subfolder="vae")
        self.vae_scale_factor_temporal = int(self.vae_config["temporal_compression_ratio"])
        self.vae_scale_factor_spatial = int(self.vae_config["spatial_compression_ratio"])
        if load_vae:
            self.vae = AutoencoderKLHunyuanVideo15.from_pretrained(
                path, subfolder="vae", torch_dtype=self.vae_dtype).to(self.device)
            self.vae.requires_grad_(False).eval()
            self.vae.enable_tiling()
        if load_condition_encoder:
            self.text_pipeline = self.load_conditioning_pipeline(path, self.text_encoder_dtype, self.device)
            for encoder in (self.text_pipeline.text_encoder, self.text_pipeline.text_encoder_2):
                encoder.requires_grad_(False).eval()
        if load_transformer:
            device = get_backend().host_device if fsdp2_enabled(self.config) else self.device
            self.transformer = HunyuanVideo15Transformer3DModel.from_pretrained(
                path, subfolder="transformer", torch_dtype=self.transformer_param_dtype).to(device)
            if self.transformer.config.task_type != "t2v" or self.transformer.config.use_meanflow:
                raise ValueError("HunyuanVideo 1.5 DMD currently supports base T2V checkpoints only.")

    @staticmethod
    def load_conditioning_pipeline(path, dtype, device):
        # Diffusers 0.41 reads vae.config even for text-only pipelines. Supply
        # a metadata-only VAE during construction, then discard it before .to.
        with torch.device("meta"):
            vae = AutoencoderKLHunyuanVideo15.from_config(
                AutoencoderKLHunyuanVideo15.load_config(path, subfolder="vae"))
        pipeline = HunyuanVideo15Pipeline.from_pretrained(
            path, transformer=None, vae=vae, torch_dtype=dtype)
        pipeline.register_modules(vae=None)
        return pipeline.to(device)

    def reuse_frozen_components_from(self, source):
        super().reuse_frozen_components_from(source)
        self.vae_scale_factor_temporal = source.vae_scale_factor_temporal
        self.vae_scale_factor_spatial = source.vae_scale_factor_spatial

    def denoiser_module(self):
        return self.transformer

    def set_full_trainable(self):
        super().set_full_trainable()
        # The final block's text output is discarded by the upstream model.
        # Exclude these disconnected parameters from Adam and its checkpoint.
        final = self.transformer.transformer_blocks[-1]
        final.attn.to_add_out.requires_grad_(False)
        final.ff_context.requires_grad_(False)

    def _latent_channels(self):
        return int(self.vae_config["latent_channels"])

    def fsdp2_shard_plan(self, fsdp_config):
        reshard = fsdp_config["reshard_after_forward"]
        return [{"modules": self.transformer.transformer_blocks,
                 "reshard_after_forward": reshard["block_reshard"]},
                {"module": self.transformer, "reshard_after_forward": reshard["root_reshard"]}]

    @torch.no_grad()
    def encode_prompt_condition(self, prompt):
        values = self.text_pipeline.encode_prompt(prompt=prompt, device=self.device, dtype=self.running_dtype)
        return dict(zip(self.condition_keys, values, strict=True))

    def encode_condition(self, sample):
        return self.encode_prompt_condition(sample["conditioning"]["prompt"])

    def _encode_latent(self, sample, mode):
        inputs = sample["inputs"]
        if "latents" in inputs:
            return inputs["latents"].to(device=self.device, dtype=self.latent_dtype)
        video = inputs["video"].to(device=self.device, dtype=self.vae_dtype)
        if video.ndim == 4:
            video = video.unsqueeze(0)
        with torch.no_grad():
            latent = getattr(self.vae.encode(video).latent_dist, mode)()
        return latent.to(self.latent_dtype) * float(self.vae_config["scaling_factor"])

    def encode_to_latent(self, sample):
        return self._encode_latent(sample, "sample")

    def encode_to_cache_latent(self, sample):
        return self._encode_latent(sample, "mode")

    def prepare_denoiser_input(self, noisy_latent, condition=None):
        if noisy_latent.ndim != 5 or noisy_latent.shape[1] != self._latent_channels():
            raise ValueError("HunyuanVideo 1.5 expects latent [B,32,T,H,W].")
        # The base T2V checkpoint still expects 32 zero condition channels and
        # one zero task-mask channel, exactly as the upstream T2V pipeline does.
        latent = noisy_latent.to(device=self.device, dtype=self.running_dtype)
        mask = torch.zeros_like(latent[:, :1])
        return torch.cat((latent, torch.zeros_like(latent), mask), dim=1)

    def denoise(self, denoiser_input, timestep_or_sigma, condition):
        timestep = (timestep_or_sigma.reshape(-1).float() * 1000).to(device=self.device, dtype=self.running_dtype)
        image_embeds = denoiser_input.new_zeros(
            denoiser_input.shape[0], 729, self.transformer.config.image_embed_dim)
        with self.transformer_forward_context():
            return self.transformer(hidden_states=denoiser_input, timestep=timestep,
                                    image_embeds=image_embeds, return_dict=False, **condition)[0]

    def postprocess_denoiser_output(self, prediction, denoiser_input):
        return prediction

    @torch.no_grad()
    def decode_latent(self, latent):
        return self.vae.decode(latent.to(self.vae_dtype) / float(self.vae_config["scaling_factor"]),
                               return_dict=False)[0]
