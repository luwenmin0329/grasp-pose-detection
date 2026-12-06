# -*- coding: utf-8 -*-
"""把模板 + three.js + 可视化数据拼成一个自包含 HTML。

为什么内联而不是外链：交付物是单个文件，双击就能开，不依赖网络、
也不依赖同目录的其他文件，方便直接发给别人看或录屏。
"""
from pathlib import Path

VIZ = Path(r"D:\hqyj_ai\project\grasp-det\outputs\viz")
TPL = VIZ / "template.html"
THREE = VIZ / "three.min.js"
DATA = VIZ / "grasp_viz.json"
OUT = VIZ / "grasp_viz.html"

tpl = TPL.read_text(encoding="utf-8")
three = THREE.read_text(encoding="utf-8", errors="strict")
data = DATA.read_text(encoding="utf-8")

# three.min.js 里若出现 </script 会提前闭合脚本标签，必须转义
three_safe = three.replace("</script", "<\\/script")
data_safe = data.replace("</script", "<\\/script")

if "__THREE_JS__" not in tpl or "__VIZ_DATA__" not in tpl:
    raise SystemExit("模板缺少占位符")

out = tpl.replace("__THREE_JS__", three_safe).replace("__VIZ_DATA__", data_safe)
OUT.write_text(out, encoding="utf-8")

print("three.min.js %.0f KB｜data %.2f MB｜html %.2f MB"
      % (len(three) / 1024, len(data) / 1e6, len(out) / 1e6))
print("写出:", OUT)
