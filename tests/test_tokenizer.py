from src.tokenizer import ArithmeticTokenizer


def test_tokenizer_round_trip_add():
    tokenizer = ArithmeticTokenizer.create()

    text = "ADD 60 43 = 040<EOS>"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    assert decoded == text


def test_tokenizer_round_trip_sub():
    tokenizer = ArithmeticTokenizer.create()

    text = "SUB 38 72 = 65<EOS>"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    assert decoded == text


def test_tokenizer_round_trip_mul():
    tokenizer = ArithmeticTokenizer.create()

    text = "MUL 73 84 = 6771<EOS>"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    assert decoded == text


def test_tokenizer_adds_bos():
    tokenizer = ArithmeticTokenizer.create()

    text = "ADD 60 43 = 040<EOS>"
    ids = tokenizer.encode(text)

    assert ids[0] == tokenizer.bos_id


def test_vocab_size():
    tokenizer = ArithmeticTokenizer.create()

    assert tokenizer.vocab_size == 18
