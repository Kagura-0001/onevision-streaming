from ov_local.model import eos_token_ids


class Tok:
    unk_token_id = 0

    def __init__(self, vocab):
        self.vocab = vocab

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)


def test_reads_ids_from_tokenizer():
    tok = Tok({"<|im_end|>": 11, "<|endoftext|>": 12})
    assert eos_token_ids(tok) == [11, 12]


def test_im_end_comes_first_and_fallbacks():
    assert eos_token_ids(Tok({})) == [248046, 248044]
    assert eos_token_ids(Tok({"<|endoftext|>": 7})) == [248046, 7]


def test_tokenizer_errors_and_duplicates():
    class Broken:
        def convert_tokens_to_ids(self, token):
            raise KeyError(token)

    assert eos_token_ids(Broken()) == [248046, 248044]

    class Same:
        unk_token_id = None

        def convert_tokens_to_ids(self, token):
            return 5

    assert eos_token_ids(Same()) == [5]
