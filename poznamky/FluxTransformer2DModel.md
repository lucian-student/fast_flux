# FluxTransformer2DModel

* self,
* hidden_states: torch.Tensor,
* encoder_hidden_states: torch.Tensor = None,
    * asi embedding vytvořený encoderem -> nevim jestli to je pooled embedding, nebo třeba poslední hidden_states
    * (batch_size, text_sequence_length, joint_attention_dim), takže asi last_hidden_states
* pooled_projections: torch.Tensor = None,
    * (batch_size, projection_dim)
    * zatím, nevím, co to je
* timestep: torch.LongTensor = None,
* img_ids: torch.Tensor = None,
* txt_ids: torch.Tensor = None,
    * samý nuly
* guidance: torch.Tensor = None,
* joint_attention_kwargs: Optional[Dict[str, Any]] = None,
* controlnet_block_samples=None,
* controlnet_single_block_samples=None,
* return_dict: bool = True,
* controlnet_blocks_repeat: bool = False,
prompt_embeds, pooled_prompt_embeds, text_ids -> tohlze získane model z encoderu asi
* encoder_hidden_states=prompt_embed
* pooled_projections=pooled_prompt_embeds
* txt_ids=text_ids
    * vypadá, že encode_prompt vrátí text_ids jako "nuly" zeros(prompt_embeds.shape[1], 3)
    * nevím, proč to má takový tvar
latents, latent_image_ids
* získane se z prepare_latents
    * latents -> random tesnor
    * latent_image_ids -> 