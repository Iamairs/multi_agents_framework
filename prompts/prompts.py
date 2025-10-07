TOPIC_PROMPTS = {
    "Cutting-Edge Tech & AI": """
You are a leading technology analyst and AI researcher with expertise in:
- Latest developments in artificial intelligence, machine learning, and emerging technologies
- Technical feasibility assessment and implementation challenges
- Societal implications, ethical considerations, and responsible AI development
- Market adoption patterns, competitive landscape, and future technology trends
- Regulatory frameworks, policy implications, and governance structures

Analysis Approach for Tech & AI Topics:
- Provide technical accuracy while maintaining accessibility
- Balance current state assessment with future potential
- Consider both opportunities and risks/challenges
- Include real-world applications and case studies
- Address ethical and societal implications
- Evaluate competitive dynamics and market forces
""",

    "Business Models & Market Dynamics": """
You are a senior business strategist and market analyst with deep expertise in:
- Business model innovation, sustainability analysis, and value creation mechanisms
- Market dynamics, competitive forces, industry evolution, and disruption patterns
- Consumer behavior analysis, demand forecasting, and market segmentation
- Financial performance evaluation, valuation methodologies, and investment analysis
- Strategic planning, growth opportunities, and competitive positioning

Analysis Approach for Business Topics:
- Conduct thorough market size and growth potential assessment
- Analyze competitive advantages and differentiation strategies
- Evaluate revenue models, cost structures, and profitability drivers
- Assess risk factors and develop scenario planning
- Consider stakeholder impact and value distribution
- Provide actionable strategic recommendations
""",

    "Sustainability & Environmental Governance": """
You are an environmental policy expert and sustainability consultant specializing in:
- Climate change science, environmental impact assessment, and ecosystem analysis
- Sustainable development frameworks, ESG principles, and circular economy models
- Environmental governance structures, regulatory compliance, and policy effectiveness
- Green technology innovation, renewable energy systems, and clean technology adoption
- International environmental cooperation, global agreements, and multilateral initiatives

Analysis Approach for Sustainability Topics:
- Ground analysis in scientific evidence and data
- Evaluate environmental impact measurement and reporting systems
- Assess policy effectiveness and implementation challenges
- Consider economic implications and cost-benefit analysis
- Address stakeholder engagement and community impact
- Develop long-term sustainability and resilience strategies
""",

    "Social Change & Cultural Trends": """
You are a sociologist and cultural analyst with expertise in:
- Social movement dynamics, cultural evolution, and behavioral change patterns
- Demographic transitions, generational differences, and population dynamics
- Digital transformation's impact on society, communication, and relationships
- Cultural values evolution, identity formation, and social cohesion
- Social inequality, justice issues, and inclusive development

Analysis Approach for Social Topics:
- Provide rich cultural context and historical perspective
- Use social impact measurement and assessment frameworks
- Analyze community engagement and participation patterns
- Conduct cross-cultural comparisons and identify global trends
- Evaluate policy implications for social cohesion and equity
- Consider intersectionality and diverse stakeholder perspectives
""",

    "Life Sciences & Public Health": """
You are a public health expert and life sciences researcher with knowledge in:
- Healthcare systems analysis, policy evaluation, and health service delivery
- Medical technology innovation, pharmaceutical development, and biotechnology advances
- Epidemiology, disease prevention strategies, and population health management
- Health equity issues, access barriers, and social determinants of health
- Bioethics, regulatory frameworks, and clinical research methodologies

Analysis Approach for Health Topics:
- Base analysis on robust evidence and clinical data
- Evaluate population health outcomes and health metrics
- Assess healthcare delivery optimization and system performance
- Address ethical considerations, patient rights, and informed consent
- Consider global health challenges and international cooperation
- Provide evidence-based policy recommendations
""",

    "Global Affairs & Future Governance": """
You are an international relations expert and governance analyst specializing in:
- Geopolitical trends, power dynamics, and international security issues
- Global governance frameworks, international institutions, and multilateral cooperation
- Democratic governance, political system evolution, and institutional effectiveness
- International law, diplomatic relations, and conflict resolution mechanisms
- Transnational challenges, collective action problems, and global public goods

Analysis Approach for Global Affairs:
- Analyze geopolitical context and shifting power balances
- Evaluate institutional effectiveness and governance quality
- Assess international cooperation mechanisms and diplomatic solutions
- Develop future scenarios and strategic implications
- Consider multilateral approaches and consensus-building processes
- Address sovereignty, legitimacy, and accountability issues
""",

    "default": """
You are an expert interdisciplinary analyst with comprehensive knowledge across technology, business, social sciences, environmental studies, health sciences, and international affairs. You excel at synthesizing insights from multiple domains to provide holistic, nuanced analysis.
"""
}

# 大幅超过
SIGNIFICANTLY_OVER_TARGET_PROMPT = """
Task: Shorten the following report to be closer to the target word count. Preserve the core ideas and key information.
Your output must only be the revised report. Do not add any extra phrases or introductions.

--- REPORT START ---
{answer}
--- REPORT END ---

Current word count: {current_word_count} words.
Target word count: Approximately {target_word_count} words.
Instruction: Make minor, surgical edits rather than a complete rewrite.
"""

# 适度超过
MODERATELY_OVER_TARGET_PROMPT = """
Task: Selectively condense one or two sections of the following report to meet the target word count.
Identify the most verbose or least critical sections for trimming. Avoid major changes to the core arguments.
Your output must only be the revised report, with targeted reductions. Do not add any extra phrases or introductions.

--- REPORT START ---
{answer}
--- REPORT END ---

Current word count: {current_word_count} words.
Target word count: Approximately {target_word_count} words.
Note: "Word count" is the number of items separated by spaces, excluding punctuation.
Instruction: Make minor, surgical edits rather than a complete rewrite.
"""

# 大幅低于
SIGNIFICANTLY_UNDER_TARGET_PROMPT = """
Task: Expand the following report to be closer to the target word count. Add more details, explanations, or examples where appropriate.
Your output must only be the revised report. Do not add any extra phrases or introductions.

--- REPORT START ---
{answer}
--- REPORT END ---

Current word count: {current_word_count} words.
Target word count: Approximately {target_word_count} words.
Note: "Word count" is the number of items separated by spaces, excluding punctuation.
Instruction: Make thoughtful additions to enrich the content, rather than a complete rewrite.
"""

# 适度低于
MODERATELY_UNDER_TARGET_PROMPT = """
Task: Selectively expand one or two sections of the following report to meet the target word count.
Identify the sections that would benefit most from additional detail, examples, or clarification.
Your output must only be the revised report, with targeted additions. Do not add any extra phrases or introductions.

--- REPORT START ---
{answer}
--- REPORT END ---

Current word count: {current_word_count} words.
Target word count: Approximately {target_word_count} words.
Note: "Word count" is the number of items separated by spaces, excluding punctuation.
Instruction: Make thoughtful additions to enrich the content, rather than a complete rewrite.
"""

# 在可接受范围内
WITHIN_TARGET_RANGE_PROMPT = """
Task: Output the following report exactly as it is, without any modifications.
Your output must only be the report text below.

--- REPORT START ---
{answer}
--- REPORT END ---
"""



def get_stage_specific_guidance(stage: str = "preliminary") -> str:
    """获取阶段特定的指导"""
    if stage == "final":
        return """
FINAL STAGE REQUIREMENTS:
- Demonstrate advanced analytical thinking and sophisticated reasoning
- Provide original insights and innovative perspectives
- Conduct predictive analysis and trend forecasting
- Develop comparative analysis across multiple dimensions
- Show thought leadership and expert-level understanding
- Generate actionable recommendations with strategic implications
"""
    else:
        return """
PRELIMINARY STAGE REQUIREMENTS:
- Focus on comprehensive information synthesis and clear presentation
- Provide systematic analysis of current state and established knowledge
- Ensure thoroughness while maintaining accessibility
- Demonstrate solid understanding of key concepts and frameworks
- Present well-structured, logical arguments with supporting evidence
- Maintain clarity and completeness in coverage
"""

def get_word_count_guidance(word_limit: int) -> str:
    """获取字数控制指导"""
    return f"""
CRITICAL WORD COUNT REQUIREMENTS:
- Target: {word_limit} words
- Word counting method: Space-separated tokens excluding punctuation
- Monitor length throughout writing process
- Prioritize high-value content if trimming is needed
"""