"""Import uses ordinary song keys and cannot replace a song, even through an alias."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from yue2_comfy import checkpoints, discovery, download, import_audio as imp, loader, notation, songs
from yue2_comfy.staged import resolve


def test_import_template_starts_with_a_recording_and_no_saved_edits():
    path = Path(__file__).resolve().parents[1] / "example_workflows" / "13 - Import and edit a recording.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["type"]: node for node in graph["nodes"]}
    links = {link[0]: link for link in graph["links"]}

    def source(kind, name):
        target = nodes[kind]
        index, pin = next((i, item) for i, item in enumerate(target["inputs"]) if item["name"] == name)
        link, origin, slot, dest, port, value = links[pin["link"]]
        assert (dest, port, value) == (target["id"], index, pin["type"])
        node = next(n for n in graph["nodes"] if n["id"] == origin)
        assert link in node["outputs"][slot]["links"]
        return node["type"], node["outputs"][slot]["name"]

    assert path.with_suffix(".jpg").is_file()
    assert nodes["LoadAudio"]["widgets_values"][0] == ""
    for kind in ("YuE2Transcribe", "YuE2ImportAudio"):
        assert source(kind, "audio") == ("LoadAudio", "AUDIO")
        assert source(kind, "options") == ("YuE2Options", "options")
    for field in ("lyrics", "score_abc"):
        assert source("YuE2ImportAudio", field) == ("YuE2Transcribe", field)
    assert source("YuE2EditTrack", "audio") == ("YuE2ImportAudio", "audio")
    assert source("SaveAudioAdvanced", "audio") == ("YuE2EditTrack", "audio")
    reader = nodes["YuE2Transcribe"]
    assert reader["widgets_values_named"]["lyrics_auto_recognition"] is True
    assert reader["widgets_values_named"]["transcription_model"] == "SheetSage2 Refined + HeadBeats"
    assert reader["widgets_values"] == list(reader["widgets_values_named"].values())
    assert nodes["YuE2EditTrack"]["widgets_values"][1:] == ["", "", True]


def test_import_does_not_replace_a_song_or_one_of_its_aliases(tmp_path):
    store = songs.Store(str(tmp_path))
    song = songs.made("generated", "style", "", 0, {}, "", [1], None, [2], [[0, 0, 1]],
                      bytes(256), 48000, 2, 1856)
    name, alias = "1" * 64, "2" * 64
    store.put(name, song)
    store.alias(alias, name)
    reopened = songs.Store(str(tmp_path))
    for key in (name, alias):
        with pytest.raises(ValueError, match="already"):
            reopened.put(key, song, only_new=True)
        assert reopened.get(key).origin == "generated"
        assert reopened.canonical(key) == name


def test_ftw_rejected_before_fetching_any_import_weights(monkeypatch):
    from yue2_comfy import repack

    monkeypatch.setattr(loader, "read_header", lambda _: {})
    monkeypatch.setattr(repack, "layer_count", lambda _: 38)
    with pytest.raises(ValueError, match="28 layers.*38 layers"):
        imp.encoder_source(discovery.Files(repack="ftw"), resolve(None), None)


def test_pinned_weight_reuse_and_offline_refusal(tmp_path, monkeypatch):
    part = imp.HEAD._replace(size=4, sha256=hashlib.sha256(b"good").hexdigest())
    folder = tmp_path / part.folder
    folder.mkdir()
    path = folder / part.name
    calls = []

    def fetch(repo, wanted, label, progress, revision, sizes):
        calls.append((repo, wanted, revision, sizes))
        path.write_bytes(b"good")

    monkeypatch.setattr(download, "fetch", fetch)
    with pytest.raises(FileNotFoundError, match=part.name):
        imp._weight(part, [], tmp_path, {"download": "off"}, None)
    assert imp._weight(part, [], tmp_path, {}, None) == path
    assert imp._weight(part, [tmp_path], tmp_path / "other", {"download": "off"}, None) == path
    assert calls == [(part.repo, {part.name: str(path)}, part.revision, {part.name: 4})]
    for content in (b"bad", b"nope"):
        path.write_bytes(content)
        os.utime(path, (1000, 1000))
        with pytest.raises(ValueError, match="SHA-256"):
            imp._weight(part, [], tmp_path, {}, None)
        assert path.read_bytes() == content


@pytest.mark.parametrize("samples", [48000, 48001, 49856, 49857, 96000])
def test_recording_is_never_shortened(samples):
    torch = pytest.importorskip("torch")
    from yue2_comfy.audio_encoding import recording

    x = torch.linspace(-1, 1, samples)[None, None]
    y = recording(dict(waveform=x, sample_rate=48000))
    assert y.shape[:2] == (1, 2)
    assert (y.shape[-1] + 64) % 1920 == 0
    assert 0 <= y.shape[-1] - samples < 1920
    assert torch.equal(y[..., :samples], x.expand(-1, 2, -1))
    assert not y[..., samples:].any()


def test_resample_and_invalid_input():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from yue2_comfy.audio_encoding import recording

    assert recording(dict(waveform=torch.zeros(1, 44100), sample_rate=44100)).shape == (1, 2, 49856)
    for x in (torch.zeros(2, 2, 48000), torch.zeros(1, 4, 48000), torch.zeros(1, 1, 55),
              torch.full((1, 1, 48000), float("nan"))):
        with pytest.raises(ValueError):
            recording(dict(waveform=x, sample_rate=48000))


def test_windows_cover_even_a_tail_shorter_than_the_overlap():
    pytest.importorskip("torch")
    from yue2_comfy.audio_encoding import windows

    for size in (25, 511, 512, 513, 768, 769, 1490, 9001):
        covered = set()
        for start, stop, low, high in windows(size):
            assert start <= low < high <= stop <= size and stop - start <= 512
            covered.update(range(low, high))
        assert covered == set(range(size))


@pytest.mark.parametrize("score,cot", [("", "off"), (notation.blank(4), "melody")])
def test_import_keeps_audio_and_prompts_across_restart(monkeypatch, tmp_path, score, cot):
    torch = pytest.importorskip("torch")
    from yue2_comfy import audio_encoding as encode

    folder = str(tmp_path / "songs")
    monkeypatch.setattr(songs, "_store", songs.Store(folder))
    monkeypatch.setattr(checkpoints, "remember", lambda *_: None)
    monkeypatch.setattr(download, "ensure", lambda *_: discovery.Files(repack="model"))
    monkeypatch.setattr(imp, "encoder_source", lambda *_: ("model", "vae.encoder."))
    monkeypatch.setattr(imp, "weights", lambda *_: ("mert", "head"))
    monkeypatch.setattr(imp, "prompts", lambda *_: ([1, 2], [3]))
    monkeypatch.setattr(loader, "_free_comfy_vram", lambda *_: None)
    monkeypatch.setattr(loader, "_empty_cache", lambda: None)
    monkeypatch.setattr(encode, "features", lambda path, wave, frames, *_: frames)
    monkeypatch.setattr(encode, "tokens", lambda path, frames, *_: [5] * frames)
    monkeypatch.setattr(encode, "latents", lambda path, prefix, wave, frames, *_: torch.zeros(frames, 64))
    node = imp.YuE2ImportAudio()
    audio = dict(waveform=torch.randn(1, 2, 48000) * .1, sample_rate=48000)
    args = dict(audio=audio, options={"download": "off", "device": "cpu"}, score_abc=score, style="jazz")
    result, = node.import_audio(**args)
    songs._store = songs.Store(folder)
    song = songs.recall(result["waveform"], 48000)
    assert song.settings["cot"] == cot and song.style == "jazz"
    assert song.frames == len(song.codec) == 26 and song.noise == [[0, 0, 26]]
    assert torch.equal(songs.mixed_waveform(song), result["waveform"])
    monkeypatch.setattr(imp, "weights", lambda *_: pytest.fail("encoded twice"))
    node.import_audio(**args)
    with pytest.raises(ValueError, match="existing song"):
        node.import_audio(**dict(args, style="metal"))
    assert songs.recall(result["waveform"], 48000).style == "jazz"


def test_pair_is_installed_only_for_import_and_uses_the_registered_lora_roots(monkeypatch, tmp_path):
    from yue2_comfy import paths
    from yue2_comfy.lora import catalogue, node
    from yue2_comfy.progress import NodeProgress

    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    for label in ("ADAPTER", "HEAD", "MERT"):
        spec = getattr(imp, label)
        monkeypatch.setattr(imp, label, spec._replace(size=4, sha256=hashlib.sha256(b"test").hexdigest()))

    def fetch(repo, wanted, label, progress, revision, sizes):
        from pathlib import Path

        destination = Path(next(iter(wanted.values())))
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_bytes(b"test")

    def picked(text):
        import json

        row, = json.loads(text)
        assert row == {"name": "YuE2/" + imp.ADAPTER.name, "ar": 0, "nar": 1}
        return [dict(row, sha256=imp.ADAPTER.sha256)]

    monkeypatch.setattr(download, "fetch", fetch)
    monkeypatch.setattr(catalogue, "entries", lambda: [])
    monkeypatch.setattr(node, "picked", picked)
    settings = resolve(None)
    mert, head = imp.weights(settings, NodeProgress(None))
    assert mert == tmp_path / "audio_encoders" / imp.MERT.folder / imp.MERT.name
    assert head == tmp_path / imp.HEAD.folder / imp.HEAD.name
    assert (tmp_path / "loras" / "YuE2" / imp.ADAPTER.name).is_file()
    assert settings["import_adapter"] == settings["loras"][0]["sha256"] == imp.ADAPTER.sha256


def test_a_replaced_adapter_cannot_be_applied_to_an_import(monkeypatch):
    from types import SimpleNamespace
    from yue2_comfy import edit_track, staged
    from yue2_comfy.lora import catalogue

    monkeypatch.setattr(staged, "adapters", lambda *_: (SimpleNamespace(path="adapter"),))
    monkeypatch.setattr(catalogue, "identity", lambda _: "replaced")
    with pytest.raises(ValueError, match="adapter.*changed"):
        edit_track._edit_adapters([], {"import_adapter": imp.ADAPTER.sha256}, None)


def test_real_import_on_a_local_checkpoint_if_available(monkeypatch, tmp_path):
    """Opt in with an isolated YUE2_TEST_IMPORT_ROOT containing the 3B repack and all three weights."""
    root = os.environ.get("YUE2_TEST_IMPORT_ROOT")
    if not root or not os.path.isdir(root):
        pytest.skip("local import weights not supplied")
    torch = pytest.importorskip("torch")
    from yue2_comfy import paths
    from yue2_comfy.lora import catalogue

    monkeypatch.setenv(paths.ENV_ROOT, root)
    monkeypatch.setattr(paths, "user_dir", lambda: str(tmp_path))
    monkeypatch.setattr(catalogue, "roots", paths.lora_roots)
    monkeypatch.setattr(checkpoints, "roots", paths.search_roots)
    t = torch.arange(48000 * 31) / 48000
    original = (.15 * torch.sin(t * 2073.45))[None, None]
    options = dict(download="off", low_vram=True, device=os.environ.get("YUE2_TEST_IMPORT_DEVICE", "cuda:0"))
    audio, = imp.YuE2ImportAudio().import_audio(dict(waveform=original, sample_rate=48000), options)
    song = songs.recall(audio["waveform"], 48000)
    assert song.frames == 776 and song.origin == imp.ORIGIN
    assert torch.equal(songs.mixed_waveform(song)[:, :1, :original.shape[-1]], original)
    assert len(set(song.codec)) > 1 and song.settings["import_adapter"] == imp.ADAPTER.sha256
    assert song.settings["loras"][0]["nar"] == 1 and song.settings["loras"][0]["ar"] == 0
