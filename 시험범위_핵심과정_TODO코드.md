# 시험 범위 핵심 과정 + TODO 코드

시험 범위는 다음 3개다.

1. 데이터 생성을 위한 프롬프트 설계
2. 탐색적 데이터 분석 및 상관관계 해석
3. RAG 워크플로 이해 및 구현

---

## 1. 데이터 생성을 위한 프롬프트 설계

### 해당 파일

- `(과제-문제) 2-2_합성 데이터 생성 과제.ipynb`
- `(실습-문제) 2-2_합성 데이터 실습.ipynb`

### 핵심 과정

`목표 정의 → 출력 형식 지정 → 예시 또는 페르소나 제공 → 데이터 생성 → LLM 평가 → 기준 점수로 필터링`

### 꼭 알아야 할 개념

| 방식 | 의미 | 특징 |
|---|---|---|
| Zero-shot | 예시 없이 지시만 제공 | 간단하지만 결과 편차가 큼 |
| Few-shot | 원하는 입력·출력 예시 제공 | 출력 형식과 품질이 안정적 |
| CoT | 단계적으로 생각하도록 지시 | 복잡한 판단·추론에 유리 |
| Persona | 역할·말투·대상 지정 | 데이터 다양성 확보 |
| Structured Output | JSON 스키마 지정 | 저장·분석·필터링이 쉬움 |
| LLM as a Judge | 다른 LLM이 생성 결과 평가 | 대량 데이터 자동 검수 가능 |

### 좋은 프롬프트의 구성

```text
[역할] 너는 고객 상담 데이터 생성 전문가다.
[목표] 배송 관련 고객 문의와 답변을 생성하라.
[조건] 문의 유형과 말투가 서로 겹치지 않게 하라.
[출력 형식] 지정한 JSON 형식만 반환하라.
[평가 기준] 정확성, 자연스러움, 다양성을 만족해야 한다.
```

### 핵심 TODO 코드: 구조화된 데이터 생성

```python
generation_prompt = """
너는 고객 상담 데이터 생성 전문가다.

배송 관련 고객 문의 데이터 5개를 생성하라.
- 질문의 표현과 난이도를 다양하게 구성한다.
- 답변은 구체적이고 자연스럽게 작성한다.
- 아래 JSON 형식만 반환한다.

{
  "samples": [
    {
      "question": "고객 질문",
      "category": "문의 유형",
      "answer": "상담 답변"
    }
  ]
}
"""

response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": generation_prompt}],
    response_format={"type": "json_object"}
)

samples = json.loads(response.choices[0].message.content)["samples"]
```

### 핵심 TODO 코드: Few-shot 프롬프트

```python
few_shot_prompt = f"""
다음 예시와 같은 방식으로 영어 문장을 자연스러운 한국어로 번역하라.

예시 1
영어: The delivery was faster than expected.
한국어: 배송이 예상보다 빨랐습니다.

예시 2
영어: I would like to cancel my order.
한국어: 주문을 취소하고 싶습니다.

영어: {sentence}
한국어:
"""
```

### 핵심 TODO 코드: 페르소나로 다양성 확보

```python
personas = [
    "친근한 20대 대학생",
    "격식을 갖춘 회사원",
    "간결하게 말하는 고령 고객"
]

generated = []
for persona in personas:
    prompt = f"""
    {persona}의 말투로 배송 지연 문의를 작성하라.
    기존 문장과 표현이 겹치지 않게 한 문장만 출력하라.
    """
    generated.append(call_llm(prompt))
```

### 핵심 TODO 코드: LLM as a Judge

```python
judge_prompt = f"""
다음 생성 데이터를 평가하라.

평가 기준:
1. 정확성: 내용이 논리적으로 맞는가?
2. 자연스러움: 실제 고객 표현처럼 자연스러운가?
3. 다양성: 기존 데이터와 표현이 겹치지 않는가?

각 항목을 1~5점으로 평가하고 JSON만 반환하라.
{{"accuracy": 0, "fluency": 0, "diversity": 0, "reason": ""}}

데이터: {sample}
"""

score = json.loads(call_llm(judge_prompt))
average = (score["accuracy"] + score["fluency"] + score["diversity"]) / 3

if average >= 4.0:
    accepted_samples.append(sample)
```

### 시험 포인트

- 출력 형식을 명확히 지정하면 파싱 실패가 줄어든다.
- Few-shot은 예시를 통해 원하는 패턴을 보여준다.
- 페르소나는 데이터의 말투와 표현 다양성을 높인다.
- 생성 데이터는 바로 사용하지 않고 평가·필터링해야 한다.
- API 키는 코드에 직접 적지 않고 환경변수로 관리한다.

---

## 2. 탐색적 데이터 분석 및 상관관계 해석

### 해당 파일

- `(과제-문제) 1-1_데이터 EDA 및 모델 학습.ipynb`
- `(실습-문제) 1-1_데이터 EDA 및 모델 학습.ipynb`

### 핵심 과정

`데이터 구조 확인 → 기초 통계 → 결측치 확인 → 이상치 확인 → 분포 시각화 → 상관관계 분석 → 전처리 방향 결정`

### 핵심 TODO 코드: 데이터 기본 확인

```python
df.shape                 # 행과 열의 수
df.head()                # 앞부분 데이터
df.info()                # 자료형과 결측치
df.describe()            # 평균, 표준편차, 사분위수 등

sample_count = df.shape[0]
feature_count = df.drop(columns="MEDV").shape[1]
```

### 핵심 TODO 코드: 결측치 확인

```python
missing_counts = df.isnull().sum().sort_values(ascending=False)

# 수치형 결측치를 중앙값으로 대체
df[numeric_columns] = df[numeric_columns].fillna(
    df[numeric_columns].median()
)
```

### 핵심 TODO 코드: IQR 이상치 탐색

```python
q1 = df["MEDV"].quantile(0.25)
q3 = df["MEDV"].quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outlier_mask = (df["MEDV"] < lower) | (df["MEDV"] > upper)
outlier_ratio = outlier_mask.mean() * 100
```

### 핵심 TODO 코드: 상관관계 분석

```python
corr_matrix = df.corr(numeric_only=True)

# 타깃 MEDV와 각 변수의 상관계수
corr_with_target = corr_matrix["MEDV"].drop("MEDV")
corr_with_target = corr_with_target.sort_values(key=abs, ascending=False)

top_corr_feature = corr_with_target.abs().idxmax()
top_corr_value = corr_with_target[top_corr_feature]
```

### 핵심 TODO 코드: 강한 상관관계 변수 쌍 찾기

```python
strong_corr_pairs = []

for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        value = corr_matrix.iloc[i, j]
        if abs(value) >= 0.7:
            strong_corr_pairs.append((
                corr_matrix.columns[i],
                corr_matrix.columns[j],
                value
            ))
```

### 핵심 TODO 코드: 히트맵

```python
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
plt.show()
```

### 상관계수 해석

| 상관계수 | 해석 |
|---:|---|
| `+1`에 가까움 | 한 변수가 증가할수록 다른 변수도 증가 |
| `-1`에 가까움 | 한 변수가 증가할수록 다른 변수는 감소 |
| `0`에 가까움 | 선형 관계가 약함 |
| 절댓값 `0.7` 이상 | 일반적으로 강한 선형 상관관계로 해석 가능 |

예를 들어 `RM`과 `MEDV`의 상관계수가 양수라면 방 개수가 많을수록 주택 가격이 높아지는 경향이 있다는 뜻이다. `LSTAT`과 `MEDV`가 음수라면 `LSTAT`이 높아질수록 주택 가격이 낮아지는 경향을 의미한다.

### 시험 포인트

- 상관계수의 **부호**는 관계의 방향, **절댓값**은 선형 관계의 강도를 뜻한다.
- 상관관계가 높다고 원인과 결과가 증명되는 것은 아니다.
- `corr()`은 기본적으로 피어슨 상관계수를 계산하며 선형 관계를 본다.
- 이상치가 상관계수와 평균을 크게 왜곡할 수 있다.
- 타깃과 높은 상관관계를 가진 특성은 예측에 유용할 가능성이 있지만 다중공선성도 확인해야 한다.

---

## 3. RAG 워크플로 이해 및 구현

### 해당 파일

- `(실습_문제)_4_1_RAG_기반_Customer_Service_AI_에이전트_개발.ipynb`

### 전체 흐름

`문서 로드 → 청킹 → 임베딩 → Vector DB 저장 → 질문 임베딩 → 유사 문서 검색 → 검색 문서와 질문을 LLM에 전달 → 답변 생성`

### 구성 요소 역할

| 구성 요소 | 역할 |
|---|---|
| Loader | PDF 등의 문서를 읽음 |
| Chunking | 긴 문서를 검색하기 좋은 작은 단위로 나눔 |
| Embedding | 문장 의미를 숫자 벡터로 변환 |
| Vector DB | 문서 벡터를 저장하고 유사 문서를 검색 |
| Retriever | 질문과 관련성이 높은 문서를 가져옴 |
| Prompt | 검색 문서와 질문을 결합 |
| LLM | 검색된 근거를 바탕으로 최종 답변 생성 |

### 핵심 TODO 코드: 문서 로드

```python
loader = PyMuPDFLoader(pdf_path)
documents = loader.load()

doc_content = "\n".join(doc.page_content for doc in documents)
```

### 핵심 TODO 코드: 키워드 검색

```python
def keyword_search(documents, keyword):
    return [
        doc for doc in documents
        if keyword in doc.page_content
    ]
```

키워드 검색은 정확히 같은 단어가 있어야 찾을 수 있다. 예를 들어 문서에 `총알배송`만 있고 질문이 `빠른 배송`이면 검색하지 못할 수 있다.

### 핵심 TODO 코드: 청킹

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunked_documents = text_splitter.split_documents(all_documents)
```

- `chunk_size`가 너무 크면 불필요한 내용까지 검색될 수 있다.
- 너무 작으면 문맥이 끊길 수 있다.
- `chunk_overlap`은 인접 청크 사이의 문맥 손실을 줄인다.

### 핵심 TODO 코드: 임베딩과 Vector DB

```python
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    documents=chunked_documents,
    embedding=embeddings,
    collection_name="customer_service"
)
```

### 핵심 TODO 코드: 의미 기반 검색

```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

related_docs = retriever.invoke("배송을 빨리 받을 수 있나요?")
```

### 핵심 TODO 코드: 검색과 생성 노드

```python
class RAGState(TypedDict):
    question: str
    context: str
    answer: str

def retrieve(state: RAGState):
    docs = retriever.invoke(state["question"])
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"context": context}

def generate(state: RAGState):
    prompt = f"""
    다음 문서만 근거로 질문에 답하세요.
    문서에 답이 없으면 모른다고 말하세요.

    [문서]
    {state['context']}

    [질문]
    {state['question']}
    """

    response = llm.invoke(prompt)
    return {"answer": response.content}
```

### 핵심 TODO 코드: LangGraph 연결

```python
workflow = StateGraph(RAGState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

rag_graph = workflow.compile()

result = rag_graph.invoke({
    "question": "총알배송은 어떤 조건에서 가능한가요?"
})

print(result["answer"])
```

### 시험 포인트

- RAG는 모델을 다시 학습시키지 않고 외부 문서를 검색해 답변에 사용한다.
- 임베딩 검색은 정확한 단어가 달라도 의미가 비슷한 문서를 찾을 수 있다.
- Retriever의 `k`는 가져올 문서 수다.
- 검색 품질이 낮으면 생성 답변도 좋아지기 어렵다.
- 프롬프트에 `문서만 근거로 답변`과 `없으면 모른다고 답변` 조건을 넣으면 환각을 줄일 수 있다.
- LangGraph에서 State는 데이터, Node는 작업, Edge는 실행 순서를 뜻한다.

---

## 시험 직전 암기용

```text
합성 데이터: 목표·조건·형식·예시·페르소나 → 생성 → Judge 평가 → 필터링

EDA: 구조 → 통계 → 결측치 → 이상치 → 분포 → 상관관계 → 해석

RAG: Load → Split → Embed → Store → Retrieve → Prompt → Generate
```
