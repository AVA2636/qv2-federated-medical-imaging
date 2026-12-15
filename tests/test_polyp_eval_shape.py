from pathlib import Path


def test_polyp_evaluator_converts_collated_shape_to_integer_tuple():
    source = (
        Path(__file__).resolve().parents[1]
        / 'src' / 'FedBasicFunc' / 'FedTestKVA_CVC.py'
    ).read_text(encoding='utf-8')
    assert 'output_shape = tuple(int(value) for value in shape)' in source
    assert 'size=output_shape' in source
