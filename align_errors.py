"""对齐链路共享的轻量领域异常。

放在独立模块是为了让异常映射、纯 FA 运行器与 GPU 调度都能直接依赖类型，
而不必反向导入 pipeline / cloud_hotword 这类带模型与网络栈的模块。
既有模块继续 re-export 同名类。
"""


class AlignmentThresholdError(Exception):
    """首尾对齐彻底失败。携带 diag_lines 供调用方聚合打印。"""

    def __init__(self, message, diag_lines=None):
        super().__init__(message)
        self.diag_lines = diag_lines or []


class AudioDefectError(ValueError):
    """对齐侧判定的「音频缺陷」：音频内容与参考文本不符，不是请求参数问题。

    与普通 `ValueError` 分开，是因为两者的处置相反：
    - 普通 `ValueError` = 前置条件不满足（参数、语言、模型名），调用方改请求才有意义；
    - 本类 = 这份音频本身不可用，调用方应作废本章产物并重生成音频。

    应用层据此返回 400 + `type=audio_defect`，调用方（`gen-tts`）读 `type` 决定回退重跑。
    继承 `ValueError` 是兜底：未升级的调用方仍按普通 400 处理，不会崩在类型上。
    """

    def __init__(self, message, reason="coverage-gap"):
        super().__init__(message)
        self.reason = reason
