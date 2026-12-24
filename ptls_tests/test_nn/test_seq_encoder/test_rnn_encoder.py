import torch

from ptls.nn.seq_encoder.rnn_encoder import RnnEncoder
from ptls.data_load.padded_batch import PaddedBatch


def get_data():
    return PaddedBatch(
        payload=torch.arange(4*5*8).view(4, 8, 5).float(),
        length=torch.tensor([4, 2, 6, 8])
    )


def test_example():
    model = RnnEncoder(
        input_size=5,
        hidden_size=6,
        is_reduce_sequence=False,
    )

    x = get_data()

    out = model(x)
    assert out.payload.shape == (4, 8, 6)
    
    
def test_bidir():
    model = RnnEncoder(
        input_size=5,
        hidden_size=6,
        bidir=True,
        is_reduce_sequence=False,
    )

    x = get_data()

    out = model(x)
    assert out.payload.shape == (4, 8, 12)
    
    
def test_bidir_multilayer():
    model = RnnEncoder(
        input_size=5,
        hidden_size=6,
        bidir=True,
        num_layers=2,
        is_reduce_sequence=False,
    )

    x = get_data()

    out = model(x)
    assert out.payload.shape == (4, 8, 12)
    
    
def test_gru_multilayer():
    model = RnnEncoder(
        input_size=5,
        hidden_size=6,
        num_layers=3,
        type='gru',
        is_reduce_sequence=False,
    )

    x = get_data()

    out = model(x)
    assert out.payload.shape == (4, 8, 6)


def test_last_step():
    model = RnnEncoder(
        input_size=5,
        hidden_size=6,
        is_reduce_sequence=True,
    )

    x = get_data()

    h = model(x)
    assert h.shape == (4, 6)


def test_first_step():
    model = RnnEncoder(
        input_size=5,
        hidden_size=6,
        is_reduce_sequence=True,
        reducer='first_step',
    )

    x = get_data()

    h = model(x)
    model.is_reduce_sequence = False
    out = model(x)
    torch.testing.assert_close(h, out.payload[:, 0])
