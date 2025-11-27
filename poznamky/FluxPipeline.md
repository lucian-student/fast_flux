# FluxPipiline

## forward

## encode_prompt

prompt_embeds, pooled_prompt_embeds, text_ids -> tohlze získane model z encoderu asi
* encoder_hidden_states=prompt_embed
* pooled_projections=pooled_prompt_embeds
* txt_ids=text_ids
    * vypadá, že encode_prompt vrátí text_ids jako "nuly" zeros(prompt_embeds.shape[1], 3)
    * nevím, proč to má takový tvar

## prepare_latents

* batch_size,
    * num_images_per_prompt -> v našem případě 1
    * batch_size -> v našem příapdě bude taky 1
    * takže tato hodnota bude taky 1
* num_channels_latents,
    * Flux schnell má počet vstupních kanálu rovný 64 => že tato proměnná bude 64//4=16
* height,
    * výška obrázku
* width,
    * šířka obrázku 
* dtype,
    * asi float16
* device,
    * bude asi cuda
* generator,
    * v našem případě bude 'None'
* latents=None,
    * v našem příapdě budou 'None'

```
height = 2 * (int(height) // (self.vae_scale_factor * 2))
width = 2 * (int(width) // (self.vae_scale_factor * 2))
shape = (batch_size, num_channels_latents, height, width)
```
* hacky způsob jak podělit výšku a šířku scaling_factorem_vae
    * násobení dva se pokrátí

Vrací:
* latents (1,16,height/vae,width/vae) 
* latent_image_ids (height/(2 * vae) * width/ (2 * vae),3)

## _prepare_latent_image_ids

* batch_size = 1
* height -> výška vydělena vae_scale_factorem * 2
* width -> --,--
* device 
* dtype


```
latent_image_ids = torch.zeros(height, width, 3) # (height,width,3)
latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None] # (height,1)
latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :] # (1,width)
# vznikla matice, kde '0' channel jsou nuly, '1' channel s číslem řádku, '2' s číslem sloupce

latent_image_id_height, latent_image_id_width, latent_image_id_channels = latent_image_ids.shape

latent_image_ids = latent_image_ids.reshape(
    latent_image_id_height * latent_image_id_width, latent_image_id_channels
)# zplacacení, (height * width,3)
```
