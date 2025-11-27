# T5EncoderModel

To znamená, že potřebuji získat Tokenizer
* je potřeba prozkoumat pipeline udajně tam se načte tokenizer

Bere:
* input_ids: Optional[torch.LongTensor] = None,
* attention_mask: Optional[torch.FloatTensor] = None,
* inputs_embeds: Optional[torch.FloatTensor] = None,
* output_attentions: Optional[bool] = None,
* output_hidden_states: Optional[bool] = None,
* return_dict: Optional[bool] = None,

Vrací:
* BaseModelOutput
    * last_hidden_state
    * hidden_states
    * attentions