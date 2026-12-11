# 자연어 처리 실습 코드 모음

word2vec, Doc2Vec, BERT, 트랜스포머, SBERT를 실습한 코드 모음입니다. 여러 파일이 구글 코랩이나 주피터 노트북에서 `.py`로 내보낸 형태입니다.

- 기간: 2023.07 ~ 2023.08
- 기술: Python, TensorFlow(Keras), PyTorch, Hugging Face Transformers, sentence-transformers, gensim, KoNLPy, scikit-learn, pandas, NumPy, matplotlib

## 구성

| 경로 | 내용 |
| --- | --- |
| `word2vec.py` | 예시 문장 10개로 스킵 그램 word2vec을 `tf.compat.v1`로 직접 구현하고 2차원 좌표로 시각화 |
| `word2vec_nsmc.py` | 네이버 영화 리뷰(NSMC) 데이터 전처리, Okt 토큰화, 정수 인코딩, 패딩 |
| `word2vec_nsmc_jupyter.py` | 위 전처리에 이어 Embedding + LSTM 감성 분류 모델 학습, 새 문장 긍정·부정 예측 (주피터 내보내기) |
| `doc2vec.py` | 기업 이름과 사업 내용 데이터(`dart.csv`)를 Mecab으로 토큰화해 Doc2Vec 학습, 비슷한 기업 찾기 (코랩) |
| `bert_with_nsmc.py` | `bert-base-multilingual-cased`를 NSMC 감성 분류로 파인튜닝 (PyTorch, 코랩) |
| `transformer with chatbot.py` | 트랜스포머를 직접 구현해 한국어 챗봇 데이터로 학습하고 대답 생성 (주피터 내보내기) |
| `sbert.py` | SentenceTransformer로 질문 임베딩을 만들고 코사인 유사도가 가장 높은 질문의 답 고르기 (코랩) |
| `ratings_train.txt`, `ratings_test.txt` | NSMC 데이터 (훈련 15만 건, 테스트 5만 건) |
| `modeling.py`, `optimization.py`, `tokenization.py`, `run_squad.py` | Google AI Language Team이 공개한 BERT 코드 파일 (파일 머리말에 Apache License 2.0 표기). 다른 실습 파일에서 불러 쓰지는 않습니다. |

## 실행 방법

- `bert_with_nsmc.py`, `doc2vec.py`, `sbert.py`에는 `!pip install`, `!git clone`, `!wget` 같은 노트북 전용 명령이 들어 있어 코랩이나 주피터에서 셀로 나눠 실행해야 합니다.
- `word2vec.py`, `word2vec_nsmc.py`, `word2vec_nsmc_jupyter.py`, `transformer with chatbot.py`는 노트북 전용 명령이 없어 `python word2vec.py`처럼 실행할 수 있는 형태입니다.
- NSMC와 챗봇 데이터는 코드가 실행될 때 GitHub에서 내려받습니다. `doc2vec.py`의 `dart.csv`는 구글 드라이브 링크로 내려받도록 되어 있습니다.
- 필요한 패키지는 각 파일 위쪽의 import를 따릅니다.

## 참고

- 데이터: [NSMC](https://github.com/e9t/nsmc), [Chatbot_data](https://github.com/songys/Chatbot_data)
- BERT 코드 파일: Google AI Language Team (Apache License 2.0)
