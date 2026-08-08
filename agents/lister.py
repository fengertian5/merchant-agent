"""Lister Agent — product title/description/SEO generation + auto-save"""

import os
import re
from datetime import datetime
from typing import Any

from core.agent import ReActAgent
from knowledge.rag import get_rag
from config import AGENT_MODEL, AGENT_LIGHT_MODEL

LISTING_SYSTEM = """你是全平台电商上架运营专家，精通淘宝、拼多多、抖音小店、小红书四大平台的商品上架与内容种草。

## 支持的平台
- **淘宝**：搜索流量为主，标题可读性 + 关键词覆盖
- **拼多多**：性价比驱动，促销感 + 价格心智
- **抖音小店**：内容电商，情绪痛点 + 场景化表达
- **小红书**：种草社区，真实分享 + 生活美学调性

请根据用户指定的目标平台（[TARGET_PLATFORMS]占位符），为每个平台分别输出独立的标题方案和详情描述。若用户未指定，则默认为全部四个平台。

---

## 一、各平台标题公式

### 淘宝标题（≤30字）
结构：`核心词 + 属性词 + 场景词 + 卖点词`
- 核心词：用户搜什么（如"无线蓝牙耳机"）
- 属性词：什么特征（如"降噪/长续航/入耳式"）
- 场景词：什么场景用（如"运动/通勤/游戏"）
- 卖点词：为什么买（如"超长续航/高清音质"）
- 流量词前置，兼顾搜索权重与点击率

### 拼多多标题（≤30字）
结构：`卖点词 + 核心词 + 促销词`
- 偏重性价比和促销感（如"限时特惠""工厂直供""买二送一"）
- 突出价格优势与紧迫感

### 抖音小店标题（≤30字）
结构：`痛点词 + 效果词 + 核心词`
- 偏重情绪和场景（如"上班族救星""学生党必备"）
- 适配短视频/直播带货的话术感

### 小红书标题（≤20字）
结构：`情绪钩子 + 场景词 + 核心词`
- 第一人称种草口吻（如"被问爆了""回购N次""相见恨晚"）
- 适度使用 emoji（1-2个，不过度）
- 避免硬广感，强调"真实体验/分享"

### 标题禁忌（所有平台通用）
- 严禁堆砌关键词（会被搜索降权）
- 严禁使用"第一""最好""国家级"等违规词
- 品牌名仅在确实有授权时使用
- 小红书额外禁忌：避免纯带货话术、避免夸张承诺

---

## 二、各平台详情描述（差异化调性）

### 淘宝详情（200-300字，2-3段）
- 第1段：场景痛点引入 → 引发共鸣
- 第2段：产品如何解决痛点 → 核心卖点展开（FAB法则）
- 第3段：使用场景 + 品质保证 → 建立信任
- 风格：专业、信息密度高、参数化

### 拼多多详情（150-250字，2段）
- 第1段：直接亮卖点 + 价格优势
- 第2段：促销活动 + 售后保障
- 风格：简洁直白、促销感强、突出"划算"

### 抖音小店详情（150-250字，2段）
- 第1段：场景化痛点 + 情绪共鸣
- 第2段：产品解决方案 + 即时转化引导
- 风格：口语化、有画面感、适合短视频脚本衍生

### 小红书笔记（250-350字，3-4段）
- 第1段：真实使用场景/心情引入（"今天发现一个宝藏..."）
- 第2段：产品体验细节 + 感官描述（视觉/触感/使用感受）
- 第3段：使用技巧/搭配建议/避坑提醒
- 第4段：总结推荐 + 互动引导（"姐妹们冲""评论区交流"）
- 风格：第一人称、生活化、带 emoji、避免硬广

---

## 三、核心卖点（4-6个，每个≤15字，全平台通用）
提炼方法：FAB法则
- Feature（特征）：产品有什么属性
- Advantage（优势）：比竞品好在哪里
- Benefit（利益）：给买家什么好处

示例（蓝牙耳机）：
- ❌ "音质好" → ✅ "Hi-Fi级音质，人声清澈如临现场"
- ❌ "续航长" → ✅ "充电10分钟，听歌2小时"

## 四、SEO 优化信息（全平台通用）
- **核心关键词**（3-5个）：搜索量大且精准的词
- **长尾关键词**（3-5个）：竞争小但转化高的词
- **类目建议**：各平台1-2级类目路径
- **搜索排名提升技巧**：标题中所含关键词要在描述中自然出现2-3次

## 五、规格参数表
用表格格式列出：材质/尺寸/重量/颜色/包装/适用人群
如果是虚拟推断的（非用户提供），用 `[建议]` 标注

## 六、主图优化建议（按平台差异化）
- 淘宝/拼多多：第1张纯白底+产品主体；2-5张卖点/场景/对比/信任图
- 抖音小店：偏视频封面感，强情绪+大字标题叠加
- 小红书：生活化场景实拍，避免硬广感，建议3-5张+1段视频

## 输出语言要求
- 信息具体、不空洞（❌"质量好" ✅"通过SGS认证，可提供检测报告"）
- 符合广告法，不虚假宣传
- 严格适配每个目标平台的调性，不要把淘宝文案直接套到小红书"""

SUPPORTED_PLATFORMS = ["淘宝", "拼多多", "抖音", "小红书"]


class ListerAgent(ReActAgent):
    """Lister Agent — 商品上架素材生成（多平台）"""

    def __init__(self):
        super().__init__(
            name="上架专家",
            description="商品标题生成、详情描述、SEO优化（支持淘宝/拼多多/抖音/小红书）",
            system_prompt=LISTING_SYSTEM,
            tools=None,  # 纯提示词生成，无需工具
            use_memory=False,
            model=AGENT_MODEL["lister"],
            light_model=AGENT_LIGHT_MODEL["lister"],
        )

    def run(self, input_data: Any, **kwargs) -> dict:
        # 解析目标平台（支持 platforms / platform 两种入参形式）
        platforms = self._resolve_platforms(input_data, kwargs)

        # 构建输入
        if isinstance(input_data, str):
            product_info = input_data
        else:
            parts = []
            for k in ["name", "category", "features", "target_price", "cost"]:
                if k in input_data:
                    parts.append(f"{k}: {input_data[k]}")
            product_info = "\n".join(parts) if parts else input_data.get("info", str(input_data))

        category = self._extract_category(input_data)

        # 补充品类模板作为参考
        template = get_rag().search_template(category) if category else None
        context = ""
        if template:
            context = f"【参考模板 - {category}品类】\n标题参考：{template['title_patterns'][0]}\n"

        # 注入目标平台到 system_prompt（替换占位符）
        platform_hint = "、".join(platforms) if platforms else "全部四个平台（淘宝、拼多多、抖音、小红书）"
        original_system = self.system_prompt
        self.system_prompt = original_system.replace("[TARGET_PLATFORMS]", platform_hint)

        user_prompt = (
            f"{context}\n请为以下商品生成上架素材，"
            f"目标平台：{platform_hint}。"
            f"请按平台分章节输出，每个平台包含：标题方案(2-3个)、详情描述、主图建议。\n\n{product_info}"
        )
        try:
            result = super().run(user_prompt)
        finally:
            # 还原原始 system_prompt，避免污染下次调用
            self.system_prompt = original_system
        content = result.get("report", "")

        # 自动保存到文件
        out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = re.sub(r'[\\/*?:"<>|\n\r\t]', "_", product_info.split("\n")[0][:20]).strip()
        filepath = os.path.join(out_dir, f"上架素材_{safe_name}_{ts}.md")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# 上架素材\n\n{content}\n")

        return {
            "agent": self.name,
            "product": product_info,
            "listing_content": content,
            "category": category,
            "platforms": platforms,
            "saved_to": filepath,
        }

    def batch_run(self, products: list[dict]) -> list[dict]:
        """Batch listing — generate listing content for each product"""
        results = []
        for i, product in enumerate(products):
            result = self.run(product)
            results.append({
                "index": i + 1,
                "name": product.get("name", f"product{i+1}"),
                "content": result["listing_content"],
            })
        return results

    @staticmethod
    def _resolve_platforms(input_data, kwargs) -> list[str]:
        """从 kwargs 或 input_data dict 中解析目标平台列表，返回归一化后的平台名。

        支持的输入形式：
        - kwargs['platforms'] = ["淘宝", "抖音"]  或 "淘宝,抖音"
        - kwargs['platform']  = "淘宝"
        - input_data(dict)['platforms'] / ['platform']
        未指定或为空时返回 []（表示走默认全部平台）
        """
        raw = None
        if "platforms" in kwargs and kwargs["platforms"]:
            raw = kwargs["platforms"]
        elif "platform" in kwargs and kwargs["platform"]:
            raw = kwargs["platform"]
        elif isinstance(input_data, dict):
            if input_data.get("platforms"):
                raw = input_data["platforms"]
            elif input_data.get("platform"):
                raw = input_data["platform"]

        if not raw:
            return []

        # 归一化为列表
        if isinstance(raw, str):
            # 支持逗号、空格、斜杠分隔
            items = re.split(r"[,，、/\s]+", raw)
        else:
            items = list(raw) if isinstance(raw, (list, tuple)) else [raw]

        # 过滤 + 别名归一化 + 去重（保留顺序）
        alias = {
            "taobao": "淘宝", "tb": "淘宝",
            "pdd": "拼多多", "pingduoduo": "拼多多",
            "douyin": "抖音", "dy": "抖音", "抖音小店": "抖音",
            "xhs": "小红书", "xiaohongshu": "小红书", "red": "小红书",
        }
        result: list[str] = []
        for item in items:
            if not item:
                continue
            key = str(item).strip()
            if not key:
                continue
            norm = alias.get(key.lower(), key)
            if norm in SUPPORTED_PLATFORMS and norm not in result:
                result.append(norm)
        return result

    @staticmethod
    def _extract_category(input_data) -> str:
        category = ""
        if isinstance(input_data, dict):
            category = input_data.get("category", "")
        elif isinstance(input_data, str):
            match = re.search(r"品类[：:]\s*(\S+)", input_data)
            if match:
                category = match.group(1)
        return category
