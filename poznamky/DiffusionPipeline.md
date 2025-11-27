# DiffusionPipeline

config_name = "model_index.json"
model_cpu_offload_seq = None
hf_device_map = None
_optional_components = []
_exclude_from_cpu_offload = []
_load_connected_pipes = False
_is_onnx = False


## register_modules

* přidá třídě atributy z kwargů

## __setattr__ -> class wide setter(seter aplikující pro celou třídu)

## def _fetch_class_library_tuple(module):

```
diffusers_module = importlib.import_module(__name__.split(".")[0])
pipelines = getattr(diffusers_module, "pipelines")
```

kompilikovaným způsobem získaneme modul: diffusers.pipelines

```
library = not_compiled_module.__module__.split(".")[0]
```
Zíksane modul, z kterého model pochází

## def _unwrap_model(model):

* získane původní model z kompilovaného modelu

# save_pretrained

Asi mě nemusí zajíma, jelikož to nebudu potřebovat

# to(self, *args, **kwargs) -> Self:

Nevypadá důležitě

# from_pretrained

cls, pretrained_model_name_or_path: Optional[Union[str, os.PathLike]], **kwargs


* cache_dir = kwargs.pop("cache_dir", None)
* force_download = kwargs.pop("force_download", False)
* proxies = kwargs.pop("proxies", None)
* local_files_only = kwargs.pop("local_files_only", None)
* token = kwargs.pop("token", None)
* revision = kwargs.pop("revision", None)
* from_flax = kwargs.pop("from_flax", False)
* torch_dtype = kwargs.pop("torch_dtype", None)
* custom_pipeline = kwargs.pop("custom_pipeline", None)
* custom_revision = kwargs.pop("custom_revision", None)
* provider = kwargs.pop("provider", None)
* sess_options = kwargs.pop("sess_options", None)
* provider_options = kwargs.pop("provider_options", None)
* device_map = kwargs.pop("device_map", None)
* max_memory = kwargs.pop("max_memory", None)
* offload_folder = kwargs.pop("offload_folder", None)
* offload_state_dict = kwargs.pop("offload_state_dict", None)
* low_cpu_mem_usage = kwargs.pop("low_cpu_mem_usage", _LOW_CPU_MEM_USAGE_DEFAULT)
    * prý efektivnější načítaní modelu do gpu, be využití tolik RAM, ale udajně je potřeba acelerate
* variant = kwargs.pop("variant", None)
* dduf_file = kwargs.pop("dduf_file", None)
* use_safetensors = kwargs.pop("use_safetensors", None)
* use_onnx = kwargs.pop("use_onnx", None)
* load_connected_pipeline = kwargs.pop("load_connected_pipeline", False)
* quantization_config = kwargs.pop("quantization_config", None)


V kwargs, see předavá
* transformer
* text_encoder_2

Na řádku https://github.com/huggingface/diffusers/blob/01e355516bbeecf1588a24c75321895029ea1123/src/diffusers/pipelines/pipeline_utils.py#L1092C34-L1092C45

Se vytváří pipelina do init_kwargs by se měl nějak dostat tokenizer.

# download

Asi důležitá funkce, možná poukáže na to jak získat tokenizer



