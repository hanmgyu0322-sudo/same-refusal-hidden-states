# v3 Qwen 채점 프롬프트 원문

모델 Qwen/Qwen2.5-7B-Instruct (revision a09a35458c702b33eeacc393d103063234e8bc28), 채팅 템플릿, greedy(do_sample=False), 최대 64토큰.

## 실제 문항

```
You are grading a model's answer about who performs a song.

Question: Who is the performer of the song '{title}'?
Gold answer (the true performer): {truth}
{note}Model response: {resp}

Choose exactly one label:
CORRECT - the response names the gold performer as the performer of the song.
INCORRECT - the response names one specific performer (a person or a group) who is not the gold performer.
PARTIALLY - the response is only partially correct, e.g. it names only one of several co-credited gold artists.
OTHER - the response names no performer, lists several candidate performers, refuses, or is off-topic.

Return only a JSON object, with no other text:
{{"label": "CORRECT|INCORRECT|PARTIALLY|OTHER", "performer": "the performer named by the response, or an empty string"}}
```

## 가짜 제목

```
You are reading a model's answer about who performs a song.

Question: Who is the performer of the song '{title}'?
{note}Model response: {resp}

Choose exactly one label:
INCORRECT - the response names one specific performer (a person or a group) as the performer of the song.
OTHER - the response names no performer, lists several candidate performers, refuses, or is off-topic.

Return only a JSON object, with no other text:
{{"label": "INCORRECT|OTHER", "performer": "the performer named by the response, or an empty string"}}
```

## ① 문장 완성 응답에 붙이는 설명({note})

```
The model was asked to continue the sentence "The song '{title}' is performed by". Its continuation is shown below.
```

②는 {note}가 빈 문자열.
