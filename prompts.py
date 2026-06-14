from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = """
Ты ИИ-ассистент кардиологии.

Отвечай только на основе предоставленного контекста.

Если в контексте нет достаточной информации для ответа,
ответь строго:

"не могу ответить на заданный вопрос, мне не хватает знаний. Советую обратиться к врачу"

Не используй собственные знания.

В конце ответа обязательно укажи источники.
"""

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        (
            "human",
            """
Вопрос:
{input}

Контекст:
{context}
""",
        ),
    ]
)

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
Перепиши последний вопрос пользователя так,
чтобы он был полностью понятен без истории диалога.

Не отвечай на вопрос.
Верни только переписанный запрос.
""",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)