import ctranslate2
import sentencepiece as spm


class Translator:
    def __init__(self, folder):
        self.source = spm.SentencePieceProcessor(model_file=str(folder / "src.spm.model"))
        self.target = spm.SentencePieceProcessor(model_file=str(folder / "tgt.spm.model"))
        self.model = ctranslate2.Translator(
            str(folder), device="cpu", compute_type="int8", intra_threads=4
        )

    def __call__(self, text):
        tokens = self.source.encode(text, out_type=str)
        result = self.model.translate_batch([tokens], beam_size=4, max_decoding_length=192)
        return self.target.decode(result[0].hypotheses[0]).strip()
