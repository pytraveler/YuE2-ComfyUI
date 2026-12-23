"""A completed result exports its own settings, including full integer seeds and Unicode lyrics."""

import json

import pytest

from yue2_comfy import checkpoints, constants, generation_info


def test_export_and_extract_keep_the_used_values_and_hide_local_paths():
    settings = dict(constants.DEFAULT_OPTIONS, ode_steps=24,
                    checkpoint_source={"name": "fine.safetensors", "files": {"lm": "/private/fine.safetensors"}},
                    loras=[{"name": "voice", "path": "/private/voice.safetensors", "ar": 0.5, "nar": 0.7}])
    text = generation_info.encode("piano", "\u041f\u0435\u0441\u043d\u044f", (1 << 63) - 1, settings, "X:1")
    settings["ode_steps"] = 64
    data = json.loads(text)
    assert data["steps"] == 24
    assert data["score_abc"] == "X:1"
    assert "/private" not in text
    out = generation_info.YuE2GenerationInfo().extract(text)
    assert out[:5] == ("\u041f\u0435\u0441\u043d\u044f", (1 << 63) - 1, "piano", "fine.safetensors", 24)
    assert "Seed: 9223372036854775807" in out[5]
    assert checkpoints.SOURCE not in data["settings"]


@pytest.mark.parametrize("text", ["", "not json", "[]", "{}", '{"format_version":2}'])
def test_bad_or_unknown_info_has_a_useful_error(text):
    with pytest.raises(ValueError, match="generation_info"):
        generation_info.YuE2GenerationInfo().extract(text)


@pytest.mark.parametrize("title,expected", [("YuE2-RS-FTW-4.6B", "YuE2-RS-FTW-4.6B v1"),
                                             ("YuE2-RS-FTW-4.6B v2", "YuE2-RS-FTW-4.6B v2"),
                                             ("/private/local/model", "")])
def test_ftw_title_survives_without_changing_the_filename(tmp_path, title, expected):
    from yue2_comfy import discovery

    path = tmp_path / "same.safetensors"
    header = json.dumps({"__metadata__": {"modelspec.title": title}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header)
    settings = dict(constants.DEFAULT_OPTIONS)
    checkpoints.remember(settings, discovery.Files(repack=str(path)))
    text = generation_info.encode("piano", "words", 1, settings)
    assert json.loads(text).get("model_title", "") == expected
    assert "/private" not in text
    values = generation_info.YuE2GenerationInfo().extract(text)
    assert values[3] == path.name
    assert expected in values[5]


@pytest.mark.parametrize("native,layers,fmt", [(True, 28, "BF16"), (False, 28, "BF16"), (False, 38, "INT8")])
def test_diagnostics_describe_the_file_independently_of_picker_and_low_vram(
        tmp_path, caplog, native, layers, fmt):
    from yue2_comfy import discovery, repack

    prefixes = ("model.",) if native else (repack.AR_PREFIX, repack.NAR_LAYER_PREFIX)
    header = {prefix + "layers.{}.mlp.down_proj.weight".format(i): {"dtype": "BF16"}
              for prefix in prefixes for i in range(layers)}
    if fmt == "INT8":
        header[repack.AR_PREFIX + "layers.0.mlp.down_proj.comfy_quant"] = {}
        header["__metadata__"] = {"modelspec.title": "YuE2-RS-FTW-4.6B v2"}
    path = tmp_path / "renamed.safetensors"
    body = json.dumps(header).encode()
    path.write_bytes(len(body).to_bytes(8, "little") + body)
    files = discovery.Files(lm=str(path)) if native else discovery.Files(repack=str(path))
    settings = dict(constants.DEFAULT_OPTIONS, vae="rs_256_v1", low_vram=fmt != "INT8")
    with caplog.at_level("INFO"):
        checkpoints.remember(settings, files)
    assert "{} layers | file {} | VAE rs_256_v1".format(layers, fmt) in caplog.text
    assert path.name in caplog.text
    text = generation_info.encode("jazz", "words", 9, settings)
    assert str(tmp_path.name) not in text
    data = json.loads(text)
    assert data["pack_version"] == constants.PACK_VERSION
    assert data["model_layers"] == layers and data["weight_format"] == fmt
    assert data["vae"] == "rs_256_v1"
    report = generation_info.YuE2GenerationInfo().extract(text)[5]
    assert fmt in report and "Layers: {}".format(layers) in report
    assert "VAE: rs_256_v1" in report and constants.PACK_VERSION in report
    if fmt == "INT8":
        assert header["__metadata__"]["modelspec.title"] in caplog.text


def test_older_json_has_no_guessed_release_or_file_details():
    old = {"format_version": 1, "model_name": "song", "lyrics": "words", "seed": 3, "style": "jazz", "steps": 32}
    assert generation_info.YuE2GenerationInfo().extract(json.dumps(old))[5] == (
        "Model: song\nSeed: 3\nSteps: 32\n\nStyle:\njazz\n\nLyrics:\nwords")
