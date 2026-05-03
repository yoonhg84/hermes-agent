import json
from pathlib import Path


def test_normalize_tts_text_applies_core_korean_rules(tmp_path):
    from tools.tts_preprocessing import normalize_tts_text

    dict_path = tmp_path / "dict.yaml"
    dict_path.write_text(
        """
version: 1
replacements:
  services:
    GitHub: 깃허브
  hardware:
    CPU: 씨피유
  models:
    GPT-4o: 지피티 포 오
  units:
    GB: 기가바이트
""",
        encoding="utf-8",
    )

    text = (
        "GitHub PR 128은 2026년 4월 14일 오전 8:30에 열렸고, "
        "CPU usage는 37.5%이며 memory usage는 8.9GB입니다. GPT-4o 테스트도 포함됩니다."
    )

    out = normalize_tts_text(text, dictionary_path=str(dict_path))

    assert "깃허브" in out
    assert "피알" in out
    assert "백이십팔" in out
    assert "이천이십육년" in out
    assert "사월" in out
    assert "십사일" in out
    assert "여덟 시 삼십 분" in out
    assert "삼십칠 점 오 퍼센트" in out
    assert "팔 점 구 기가바이트" in out
    assert "지피티 포 오" in out


def test_normalize_tts_text_summarizes_urls_and_paths(tmp_path):
    from tools.tts_preprocessing import normalize_tts_text

    text = (
        "자세한 내용은 https://github.com/yoonhg84/hermes-agent 를 참고하고 "
        "로그는 /Users/chope/.hermes/logs/app.log 에 있습니다."
    )

    out = normalize_tts_text(text)

    assert "https://github.com" not in out
    assert "/Users/chope" not in out
    assert "링크" in out or "저장소" in out
    assert "경로" in out or "로그" in out


def test_text_to_speech_tool_applies_preprocessing_before_provider(tmp_path, monkeypatch):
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

    def fake_generate(text, output_path, _cfg):
        captured["text"] = text
        Path(output_path).write_bytes(b"fake mp3")
        return output_path

    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {
        "provider": "openai",
        "preprocessing": {
            "enabled": True,
            "dictionary_path": str(dict_path),
        },
    })
    monkeypatch.setattr(tts_tool, "_import_openai_client", lambda: object())
    monkeypatch.setattr(tts_tool, "_generate_openai_tts", fake_generate)

    out_path = tmp_path / "sample.mp3"
    result = json.loads(tts_tool.text_to_speech_tool("GitHub PR 128", output_path=str(out_path)))

    assert result["success"] is True
    assert captured["text"] != "GitHub PR 128"
    assert "깃허브" in captured["text"]
    assert "피알" in captured["text"]
    assert "백이십팔" in captured["text"]
