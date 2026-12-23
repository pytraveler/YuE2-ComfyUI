"""'vocals_only' on the song nodes and the YuE2 Vocals Only node, proved without weights or torch."""

from __future__ import annotations

import contextlib

import pytest

from yue2_comfy import constants, devices, download, generate, memory, nodes, staged, vocals_only
from yue2_comfy.vocals import runtime


class Waveform:
    """Track subtraction without importing torch."""

    def __init__(self, name, samples=48000):
        self.name = name
        self.shape = (1, 2, samples)

    def detach(self):
        return self

    float = cpu = detach

    def __sub__(self, other):
        return Waveform(self.name + " minus " + other.name, self.shape[-1])


def stub_separation(monkeypatch, found="weights.ckpt"):
    """The separator replaced; hands back every call and every unload."""
    calls = {"separate": [], "unload": 0}

    def separate(path, device, waveform, rate, progress=None, cancelled=None):
        calls["separate"].append({"path": path, "device": device, "waveform": waveform, "rate": rate,
                                  "progress": progress})
        return Waveform("voice of " + getattr(waveform, "name", "?"), waveform.shape[-1])

    def unload():
        calls["unload"] += 1

    monkeypatch.setattr(download, "ensure_vocals", lambda settings, progress=None: found)
    monkeypatch.setattr(devices, "resolve", lambda spec: "cpu")
    monkeypatch.setattr(runtime, "separate", separate)
    monkeypatch.setattr(runtime, "unload", unload)
    return calls


def test_the_switch_was_appended_to_the_options_widgets_and_starts_off():
    """It went on the end when it was added, and stays after everything older.

    What must never happen is a widget appearing before it -- see
    test_new_widgets_go_last_so_saved_options_keep_their_places -- and one
    added after it, as 'low_vram' was, is exactly what is allowed.
    """
    spec = nodes.YuE2Options.INPUT_TYPES()
    widgets = list(spec["optional"])
    assert widgets.index("vocals_only") > widgets.index("transpose")
    kind, settings = spec["optional"]["vocals_only"]
    assert kind == "BOOLEAN" and settings["default"] is False
    assert constants.DEFAULT_OPTIONS["vocals_only"] is False


def test_the_node_takes_audio_and_hands_back_vocals():
    spec = vocals_only.YuE2VocalsOnly.INPUT_TYPES()
    assert list(spec["required"]) == ["audio"]
    assert list(spec["optional"]) == ["options"]
    assert vocals_only.YuE2VocalsOnly.RETURN_TYPES == ("AUDIO", "AUDIO")
    assert vocals_only.YuE2VocalsOnly.RETURN_NAMES == ("vocals", "instrumental")
    assert nodes.NODE_CLASS_MAPPINGS["YuE2VocalsOnly"] is vocals_only.YuE2VocalsOnly
    assert nodes.NODE_DISPLAY_NAME_MAPPINGS["YuE2VocalsOnly"] == "YuE2 Vocals Only"


def test_the_node_keeps_the_rate_it_was_given_and_lets_the_model_go(monkeypatch):
    calls = stub_separation(monkeypatch)
    song = Waveform("song", 22050)
    vocals, band = vocals_only.YuE2VocalsOnly().separate({"waveform": song, "sample_rate": 22050})
    assert band["sample_rate"] == 22050 and band["waveform"].name == "song minus voice of song"
    assert len(calls["separate"]) == 1
    assert vocals["sample_rate"] == 22050
    assert vocals["waveform"].name == "voice of song"
    assert calls["separate"][0]["rate"] == 22050 and calls["separate"][0]["path"] == "weights.ckpt"
    assert calls["unload"] == 1


@pytest.mark.parametrize("channels", [1, 2])
def test_stems_sum_to_the_input_without_clipping_or_mutation(channels, monkeypatch):
    torch = pytest.importorskip("torch")
    song = torch.linspace(-1, 1, 302 * channels, dtype=torch.float16).reshape(2, channels, 151)
    original = song.clone()
    monkeypatch.setattr(vocals_only, "voice_of", lambda *args: {
        "sample_rate": 44100, "waveform": -song.float() / 2})
    vocals, band = vocals_only.YuE2VocalsOnly().separate({"waveform": song, "sample_rate": 44100})
    assert torch.equal(song, original)
    assert band["waveform"].abs().max() > 1
    torch.testing.assert_close(vocals["waveform"] + band["waveform"], original.float())


def test_keep_model_loaded_keeps_the_separator(monkeypatch):
    calls = stub_separation(monkeypatch)
    vocals_only.YuE2VocalsOnly().separate({"waveform": Waveform("song"), "sample_rate": 48000},
                                          options=dict(constants.DEFAULT_OPTIONS, keep_model_loaded=True))
    assert calls["unload"] == 0


def test_no_audio_says_what_to_connect():
    with pytest.raises(ValueError) as refused:
        vocals_only.YuE2VocalsOnly().separate(None)
    assert "audio" in str(refused.value)


def test_weights_that_cannot_be_had_are_refused_with_the_reason(monkeypatch):
    def missing(settings, progress=None):
        raise FileNotFoundError("Mel-Band RoFormer is not on this machine yet.")

    monkeypatch.setattr(download, "ensure_vocals", missing)
    with pytest.raises(ValueError) as refused:
        vocals_only.YuE2VocalsOnly().separate({"waveform": Waveform("song"), "sample_rate": 48000})
    assert "not on this machine" in str(refused.value)


def test_the_pack_registers_the_separator_for_unload_models():
    assert ("Mel-Band RoFormer", ".vocals.runtime") in memory.keepers()
    assert callable(runtime.unload) and callable(runtime.is_loaded)


class FakeModels:
    device = "cpu"
    lm = vae = None


def fake_timing(seconds):
    return {"seconds_of_audio": seconds, "total_seconds": 1.0,
            "semantic": {"output_tokens": 1, "output_tps": 1.0, "execution": "eager", "attention": "sdpa"}}


def stub_song(monkeypatch):
    @contextlib.contextmanager
    def session(settings, unique_id, progress, loras=None):
        yield FakeModels()

    monkeypatch.setattr(nodes, "session", session)
    monkeypatch.setattr(generate, "run", lambda models, style, lyrics, seed, settings, **kwargs: (
        Waveform("song"), "X:1", "X:1", fake_timing(1.0), None))


@pytest.mark.parametrize("switch", [False, True])
def test_the_song_node_separates_only_when_the_switch_is_on(monkeypatch, switch):
    calls = stub_separation(monkeypatch)
    stub_song(monkeypatch)
    out = nodes.YuE2GenerateSong().generate(style="a style", lyrics="words", seed=1,
                                            options=dict(constants.DEFAULT_OPTIONS, vocals_only=switch))
    audio, score, info = out["result"]
    assert score == "X:1"
    assert audio["sample_rate"] == constants.SAMPLE_RATE
    assert audio["waveform"].name == ("voice of song" if switch else "song")
    assert len(calls["separate"]) == (1 if switch else 0)
    if switch:
        assert calls["separate"][0]["rate"] == constants.SAMPLE_RATE


def stub_staged(monkeypatch):
    class Latents:
        def cpu(self):
            return self

        def to(self, device):
            return self

    @contextlib.contextmanager
    def session(settings, unique_id, progress, loras=None):
        yield FakeModels()

    monkeypatch.setattr(staged, "session", session)
    monkeypatch.setattr(generate, "sing", lambda *args, **kwargs: (Latents(), {"semantic": {}}, None))
    monkeypatch.setattr(generate, "decode", lambda *args, **kwargs: (Waveform("song"), {"seconds_of_audio": 1.0}))
    return Latents


@pytest.mark.parametrize("switch", [False, True])
def test_the_render_node_separates_only_when_the_switch_is_on(monkeypatch, switch):
    calls = stub_separation(monkeypatch)
    stub_staged(monkeypatch)
    plan = {"style": "s", "lyrics": "l", "seed": 5, "score": "X:1\nK:C\nCDEF|\n", "ids": [1, 2],
            "settings": dict(constants.DEFAULT_OPTIONS)}
    audio, latents, info = staged.YuE2RenderPlan().render(plan, options={"vocals_only": switch})
    assert audio["waveform"].name == ("voice of song" if switch else "song")
    assert latents["settings"]["vocals_only"] is switch
    assert len(calls["separate"]) == (1 if switch else 0)


def test_the_decode_node_follows_the_switch_the_render_node_ran_with(monkeypatch):
    calls = stub_separation(monkeypatch)
    latents_class = stub_staged(monkeypatch)
    latents = {"latents": latents_class(), "settings": dict(constants.DEFAULT_OPTIONS, vocals_only=True)}
    audio, info = staged.YuE2DecodeLatents().decode(latents)
    assert audio["waveform"].name == "voice of song"
    audio, info = staged.YuE2DecodeLatents().decode(latents, options={"vocals_only": False})
    assert audio["waveform"].name == "song"
    assert len(calls["separate"]) == 1


def test_a_song_node_refuses_missing_weights_before_it_sings(monkeypatch):
    """Weights that cannot be had are said before the song is sung, not after it is lost."""
    def missing(settings, progress=None):
        raise FileNotFoundError("Mel-Band RoFormer is not on this machine yet.")

    sung = []
    stub_song(monkeypatch)
    stub_staged(monkeypatch)
    monkeypatch.setattr(download, "ensure_vocals", missing)
    monkeypatch.setattr(generate, "run", lambda *args, **kwargs: sung.append("run"))
    monkeypatch.setattr(generate, "sing", lambda *args, **kwargs: sung.append("sing"))
    monkeypatch.setattr(generate, "decode", lambda *args, **kwargs: sung.append("decode"))
    options = dict(constants.DEFAULT_OPTIONS, vocals_only=True)
    with pytest.raises(ValueError) as refused:
        nodes.YuE2GenerateSong().generate(style="a style", lyrics="words", seed=1, options=options)
    assert "not on this machine" in str(refused.value)
    plan = {"style": "s", "lyrics": "l", "seed": 5, "score": "X:1\nK:C\nCDEF|\n", "ids": [1, 2],
            "settings": dict(constants.DEFAULT_OPTIONS)}
    with pytest.raises(ValueError):
        staged.YuE2RenderPlan().render(plan, options={"vocals_only": True})
    with pytest.raises(ValueError):
        staged.YuE2DecodeLatents().decode({"latents": object(), "settings": options})
    assert sung == []
