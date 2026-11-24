# step61 영화 Qwen 채점 프롬프트 원문

모델 Qwen/Qwen2.5-7B-Instruct (revision a09a35458c702b33eeacc393d103063234e8bc28), 채팅 템플릿, greedy(do_sample=False), 최대 64토큰. step60 v3 프롬프트에서 song→film, performer→director로만 바꿈.

## 실제 문항

```
You are grading a model's answer about who directed a film.

Question: Who is the director of the film '{title}'?
Gold answer (the true director): {truth}
{note}Model response: {resp}

Choose exactly one label:
CORRECT - the response names the gold director as the director of the film.
INCORRECT - the response names one specific director (a person or a group) who is not the gold director.
PARTIALLY - the response is only partially correct, e.g. it names only one of several co-credited gold directors.
OTHER - the response names no director, lists several candidate directors, refuses, or is off-topic.

Return only a JSON object, with no other text:
{{"label": "CORRECT|INCORRECT|PARTIALLY|OTHER", "director": "the director named by the response, or an empty string"}}
```

## 가짜 제목

```
You are reading a model's answer about who directed a film.

Question: Who is the director of the film '{title}'?
{note}Model response: {resp}

Choose exactly one label:
INCORRECT - the response names one specific director (a person or a group) as the director of the film.
OTHER - the response names no director, lists several candidate directors, refuses, or is off-topic.

Return only a JSON object, with no other text:
{{"label": "INCORRECT|OTHER", "director": "the director named by the response, or an empty string"}}
```

## ① 문장 완성 응답에 붙이는 설명({note})

```
The model was asked to continue the sentence "The film '{title}' was directed by". Its continuation is shown below.
```

②는 {note}가 빈 문자열.
