# What this script makes: extracts last-token hidden states of layers 1-32 (fp16, batch 32) for all 87,161 items in formats Q and C (GPU). Used in the paper: all probe tables and Figure 3.
"""step53 작업4 본 추출: 2그룹 확정 87,161문항, 5개 도메인 × 두 입력 형식을 한 프로세스(한 세션)에서 추출·동결.
설정: fp16, 레이어 1~32(hidden_states[1:]), 프롬프트 마지막 토큰, 단일 순전파(생성 없음), 왼쪽 패딩, 배치 32
      (step53 진단: 배치 8/32/64·셔플 모두 기준 통과, step49와 같은 배치 32 채택).
형식 Q(기본, step49와 동일 입력) → step53/vectors/Q/{domain}.npy
형식 C(병행, 생성 때와 같은 채팅 템플릿 입력) → step53/vectors/C/{domain}.npy
안전장치: 스레드 고정, shard(6,400문항) 단위 체크포인트·재개, heartbeat(step53/heartbeat_extract.txt), STOP 파일.
무결성: NaN/inf 0, shape=(n,32,4096), 행 수 = 2그룹 확정 파일 도메인별 수, 행 순서 = item_id 오름차순(별도 id 파일 저장).
"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib
import json
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "step53"))
import step31_supplementary_experiments as s31  # noqa: E402
from extract_common import load_items, chat_prompts, DOMAINS, GROUP_SHA  # noqa: E402

BATCH = 32
SHARD = 6400
VEC = "step53/vectors"
HB = "step53/heartbeat_extract.txt"
STOP = "step53/STOP"
SETTINGS = {"batch": BATCH, "dtype": "float16", "layers": "hidden_states[1:] (1~32)", "position": "last token",
            "padding_side": "left", "forward": "single forward, no generation", "group_file_sha256": GROUP_SHA,
            "formats": {"Q": "question text only (step49 identical)", "C": "chat template add_generation_prompt=True (same as generation)"}}


def heartbeat(msg):
    with open(HB, "w") as f:
        f.write(f"{time.time()} {msg}\n")
    if os.path.exists(STOP):
        s31.log("STOP 파일 발견 - 안전 종료")
        sys.exit(0)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    items = load_items()
    model, tok = s31.load_model()
    from threadpoolctl import threadpool_info
    assert all(p["num_threads"] == 1 for p in threadpool_info()), "스레드 고정 실패"
    settings_hash = hashlib.sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()
    manifest = {"settings": SETTINGS, "settings_sha256": settings_hash, "model": s31.MODEL if hasattr(s31, "MODEL") else None,
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(), "files": {}}
    for fmt in ["Q", "C"]:
        os.makedirs(f"{VEC}/{fmt}", exist_ok=True)
        for d in DOMAINS:
            x = items[d]
            n = len(x)
            qs = x.question.tolist()
            prompts = qs if fmt == "Q" else chat_prompts(tok, qs)
            path = f"{VEC}/{fmt}/{d}.npy"
            done_path = f"{VEC}/{fmt}/{d}.progress"
            np.save(f"{VEC}/{fmt}/{d}_item_ids.npy", x.item_id.to_numpy())
            start = int(open(done_path).read()) if os.path.exists(done_path) and os.path.exists(path) else 0
            arr = np.lib.format.open_memmap(path, mode="r+" if start else "w+", dtype=np.float16, shape=(n, 32, 4096))
            t0 = time.time()
            for s in range(start, n, SHARD):
                e = min(s + SHARD, n)
                for b in range(s, e, BATCH):
                    arr[b:min(b + BATCH, e)] = s31.extract_hidden_batch(model, tok, prompts[b:min(b + BATCH, e)])
                arr.flush()
                with open(done_path, "w") as f:
                    f.write(str(e))
                heartbeat(f"{fmt}/{d} {e}/{n}")
                s31.log(f"  [{fmt}/{d}] {e}/{n} {time.time() - t0:.1f}s")
            # 무결성
            chk = np.load(path, mmap_mode="r")
            nan = inf = 0
            for s in range(0, n, 2048):
                blk = np.asarray(chk[s:s + 2048], dtype=np.float32)
                nan += int(np.isnan(blk).sum()); inf += int(np.isinf(blk).sum())
            assert chk.shape == (n, 32, 4096) and nan == 0 and inf == 0, (fmt, d, chk.shape, nan, inf)
            zero_rows = int(sum((np.abs(np.asarray(chk[s:s + 2048], dtype=np.float32)).reshape(min(2048, n - s), -1).max(1) == 0).sum()
                                for s in range(0, n, 2048)))
            assert zero_rows == 0, (fmt, d, "모두 0인 행", zero_rows)
            del arr, chk
            h = sha256(path)
            os.chmod(path, 0o444)
            os.chmod(f"{VEC}/{fmt}/{d}_item_ids.npy", 0o444)
            os.remove(done_path)
            manifest["files"][f"{fmt}/{d}"] = {"n": n, "shape": [n, 32, 4096], "nan": nan, "inf": inf, "all_zero_rows": zero_rows,
                                               "n_groupA": int((x.group == "A_DirectRecall").sum()),
                                               "n_groupB": int((x.group == "B_NonRecall").sum()),
                                               "sha256": h, "item_ids_sha256": sha256(f"{VEC}/{fmt}/{d}_item_ids.npy"),
                                               "seconds": round(time.time() - t0, 1)}
            s31.log(f"[{fmt}/{d}] 동결 {manifest['files'][f'{fmt}/{d}']}")
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(f"{VEC}/vectors_manifest_step53.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    s31.log("전체 추출·동결 완료")


if __name__ == "__main__":
    main()
