"""本地 IPA 对齐历史路径的崩溃缺陷回归（《全局报告二》A-B3）。

覆盖三处曾真实触发的缺陷：
1. `_macro_route_end_cursor` 的全局自愈分支引用未定义 `req_id`；
2. `_fa_search_bounds` 引用未定义的 `chunk_info`；
3. `_fa_search_bounds` 在 `diag_out=None` 时直接调用 `append`。

这些方法无模型权重依赖，用最小构造实例与假 FA 模型直接调用，确保执行到对应行。
"""

import importlib
import sys
import threading
import types
from types import SimpleNamespace

import pytest

_MAIN_FUNCTIONS = (
    "log",
    "log_info",
    "log_warn",
    "log_error",
    "log_block",
    "register",
    "mark_running",
    "mark_done",
    "mark_failed",
    "unregister",
    "reset_for_retry",
    "note_audio_file",
)
_MISSING = object()


def _make_main_stub():
    stub = types.ModuleType("main")
    for name in _MAIN_FUNCTIONS:
        setattr(stub, name, lambda *args, **kwargs: None)
    stub.get_task_info = lambda: {}
    return stub


@pytest.fixture(scope="module")
def pipeline():
    saved_main = sys.modules.get("main", _MISSING)
    saved_pipeline = sys.modules.get("pipeline", _MISSING)
    sys.modules["main"] = _make_main_stub()
    sys.modules.pop("pipeline", None)
    try:
        module = importlib.import_module("pipeline")
        yield module
    finally:
        if saved_pipeline is _MISSING:
            sys.modules.pop("pipeline", None)
        else:
            sys.modules["pipeline"] = saved_pipeline
        if saved_main is _MISSING:
            sys.modules.pop("main", None)
        else:
            sys.modules["main"] = saved_main


class _FakeFaModel:
    """按传入文本字数产出健康词时间戳，记录每次对齐收到的文本。"""

    def __init__(self, word_count=4, duration_per_word=0.2):
        self.calls = []
        self.word_count = word_count
        self.duration_per_word = duration_per_word

    def align(self, audio, text, language):
        self.calls.append({"audio": audio, "text": list(text), "language": language})
        words = []
        for index in range(self.word_count):
            start = round(index * self.duration_per_word, 3)
            end = round(start + self.duration_per_word, 3)
            words.append(SimpleNamespace(text="字", start_time=start, end_time=end))
        return [words]


def _make_pipeline(pipeline, fa_model=None):
    instance = object.__new__(pipeline.LongAudioAlignPipeline)
    instance.config = {"language": "zh"}
    instance.fa_lock = threading.Lock()
    instance.fa_model = fa_model or _FakeFaModel()
    return instance


def test_macro_route_end_cursor_teleport_branch_logs_with_req_id(pipeline, monkeypatch):
    """retry_level=3 走全局自愈分支：能拿到 req_id 打日志并返回新游标，不抛 NameError。"""
    instance = _make_pipeline(pipeline)
    logged = []

    def record_warn(message, req_id="Unknown"):
        logged.append({"message": message, "req_id": req_id})

    monkeypatch.setattr(pipeline, "log_warn", record_warn)
    ipa_asr = "abcdefghij"
    ipa_ref = "xxcdefgyyyyyyyyyyyyy"

    result = instance._macro_route_end_cursor(
        ipa_asr, ipa_ref, 0, 0, {"start": 0.0, "end": 1.0}, retry_level=3, req_id="req-x"
    )

    new_cursor, score, fail_msg = result
    assert new_cursor == 6
    assert score >= 0.85
    assert fail_msg is None
    assert logged and logged[0]["req_id"] == "req-x"
    assert "全局自愈成功" in logged[0]["message"]


def test_macro_route_end_cursor_retry_chain_carries_req_id(pipeline, monkeypatch):
    """retry_level 逐级递增时 req_id 一路传到自愈分支。"""
    instance = _make_pipeline(pipeline)
    logged = []
    monkeypatch.setattr(pipeline, "log_warn", lambda message, req_id="Unknown": logged.append(req_id))
    # 低匹配度走完 0/1/2 三级重试，最后一级内容不存在锚点时直接返回失败，不抛 NameError。
    assert instance._macro_route_end_cursor("abcdefghij", "zzzz", 0, 0, {}, req_id="r1") == (None, 0.0, None)

    # 阈值始终不达，迫使递归走到 retry_level=3 的全局自愈分支；req_id 要一路带过去。
    monkeypatch.setattr(pipeline.Levenshtein, "ratio", lambda left, right: 0.0)
    monkeypatch.setattr(instance, "_global_teleport_anchor", lambda ipa_asr, ipa_ref, cursor: (5, 0.9))
    result = instance._macro_route_end_cursor("abcdefghij", "zzzz", 0, 0, {}, req_id="r2")
    assert result == (5, 0.9, None)
    assert logged == ["r2"]


def test_fa_search_bounds_executes_with_chunk_info_and_collects_diagnostics(pipeline):
    """传入 chunk_info 与 diag_out：执行时间戳校验与健康度评估，不抛 NameError。"""
    instance = _make_pipeline(pipeline)
    diag = []
    text = "甲乙丙丁戊己庚辛壬癸" * 4

    orig_start, orig_end, fa_res, score = instance._fa_search_bounds(
        True,
        (None, 16000),
        text,
        "zh",
        1.0,
        req_id="req-1",
        diag_out=diag,
        asr_char_count=40,
        chunk_info={"start": 10.0, "end": 11.0},
    )

    assert orig_start is not None and orig_end is not None
    assert text[orig_start:orig_end]
    assert fa_res
    assert score > 0
    assert any("[FA搜边界锚点]" in line for line in diag)
    assert any("[候选边界]" in line for line in diag)


def test_fa_search_bounds_accepts_no_diag_out(pipeline):
    """diag_out 缺省为 None：诊断收集全部跳过，不抛 AttributeError。"""
    instance = _make_pipeline(pipeline)
    text = "甲乙丙丁戊己庚辛壬癸" * 4

    orig_start, orig_end, fa_res, score = instance._fa_search_bounds(
        False, (None, 16000), text, "zh", 1.0, chunk_info={"start": 0.0, "end": 1.0}
    )

    assert orig_start is not None and orig_end is not None
    assert fa_res
    assert score > 0
    assert instance.fa_model.calls


def test_fa_search_bounds_uses_chunk_info_window_for_timestamp_validation(pipeline):
    """chunk_info 的起止窗口进入时间戳校验：窗口外的时间戳被拒绝而不是静默通过。"""
    fa_model = _FakeFaModel(word_count=1, duration_per_word=9.0)
    instance = _make_pipeline(pipeline, fa_model=fa_model)
    text = "甲乙丙丁戊己庚辛壬癸" * 4

    with pytest.raises(pipeline.FaTimestampError):
        instance._fa_search_bounds(
            True,
            (None, 16000),
            text,
            "zh",
            1.0,
            diag_out=[],
            chunk_info={"start": 0.0, "end": 1.0},
        )
