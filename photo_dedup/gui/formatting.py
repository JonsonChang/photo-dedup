"""介面共用的文字格式。"""

from datetime import datetime


def format_size(size: float) -> str:
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.2f} GB"


def format_taken_at(taken_at: datetime | None) -> str:
    return f"{taken_at:%Y/%m/%d %H:%M:%S}" if taken_at else "沒有拍攝時間"


def format_duration(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} 小時 {minutes} 分"
    if minutes:
        return f"{minutes} 分 {seconds} 秒"
    return f"{seconds} 秒"
