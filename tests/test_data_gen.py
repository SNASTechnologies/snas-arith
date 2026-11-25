from src.data_gen import (
    generateExamples,
    makeExample,
    reverseZeroPad,
)


def test_reverse_zero_pad():
    assert reverseZeroPad(37, 4) == "7300"
    assert reverseZeroPad(0, 4) == "0000"
    assert reverseZeroPad(485, 4) == "5840"


def test_render_add_example_reversed_digits():
    ex = makeExample(
        exampleId="test_add",
        split="test",
        op="ADD",
        a=37,
        b=48,
        digitWidth=2,
        reversedDigits=True,
    )

    assert ex.result == 85
    assert ex.resultWidth == 3
    assert ex.rendered == "ADD 73 84 = 580<EOS>"


def test_render_sub_example_reversed_digits():
    ex = makeExample(
        exampleId="test_sub",
        split="test",
        op="SUB",
        a=83,
        b=27,
        digitWidth=2,
        reversedDigits=True,
    )

    assert ex.result == 56
    assert ex.resultWidth == 2
    assert ex.rendered == "SUB 38 72 = 65<EOS>"


def test_render_mul_example_reversed_digits():
    ex = makeExample(
        exampleId="test_mul",
        split="test",
        op="MUL",
        a=37,
        b=48,
        digitWidth=2,
        reversedDigits=True,
    )

    assert ex.result == 1776
    assert ex.resultWidth == 4
    assert ex.rendered == "MUL 73 84 = 6771<EOS>"


def test_generate_examples_unique():
    examples = generateExamples(
        op="ADD",
        nExamples=100,
        digitWidth=2,
        split="train",
        seed=123,
        reversedDigits=True,
    )

    pairs = {(ex.a, ex.b) for ex in examples}

    assert len(examples) == 100
    assert len(pairs) == 100
    assert all(ex.op == "ADD" for ex in examples)
    assert all(ex.split == "train" for ex in examples)
