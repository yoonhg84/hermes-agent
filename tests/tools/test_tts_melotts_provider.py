import json
from pathlib import Path


def test_text_to_speech_tool_uses_melotts_provider(tmp_path, monkeypatch):
    from tools import tts_tool

    dict_path = tmp_path / "dict.yaml"
    dict_path.write_text(
        """
version: 1
replacements:
  services:
    GitHub: 깃허브
""",
        encoding="utf-8",
    )

    captured = {}

    def fake_generate(text, output_path, cfg):
        captured["text"] = text
        captured["cfg"] = cfg
        Path(output_path).write_bytes(b"RIFFfakewav")
        return output_path

    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {
        "provider": "melotts",
        "preprocessing": {
            "enabled": True,
            "dictionary_path": str(dict_path),
        },
        "melotts": {
            "language": "KR",
            "speaker": "KR",
            "device": "cpu",
        },
    })
    monkeypatch.setattr(tts_tool, "_check_melotts_available", lambda _cfg=None: True)
    monkeypatch.setattr(tts_tool, "_generate_melotts", fake_generate)
    monkeypatch.setattr(tts_tool, "_convert_to_opus", lambda p: None)

    out_path = tmp_path / "sample.wav"
    result = json.loads(tts_tool.text_to_speech_tool("GitHub PR 128", output_path=str(out_path)))

    assert result["success"] is True
    assert result["provider"] == "melotts"
    assert "깃허브" in captured["text"]
    assert "피알" in captured["text"]
    assert "백이십팔" in captured["text"]


def test_check_tts_requirements_accepts_melotts(monkeypatch):
    from tools import tts_tool

    monkeypatch.setattr(tts_tool, "_import_edge_tts", lambda: (_ for _ in ()).throw(ImportError()))
    monkeypatch.setattr(tts_tool, "_import_elevenlabs", lambda: (_ for _ in ()).throw(ImportError()))
    monkeypatch.setattr(tts_tool, "_import_openai_client", lambda: (_ for _ in ()).throw(ImportError()))
    monkeypatch.setattr(tts_tool, "_has_openai_audio_backend", lambda: False)
    monkeypatch.setattr(tts_tool, "_check_neutts_available", lambda: False)
    monkeypatch.setattr(tts_tool, "_check_melotts_available", lambda _cfg=None: True)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)

    assert tts_tool.check_tts_requirements() is True
