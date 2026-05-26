"""
제출 파일 정리 스크립트
각 버전의 submission.csv를 final_submissions/ 폴더에 모아 정리
stress_mae, overall_mae 기준으로 랭킹 표시
"""
import json
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
FINAL_DIR = BASE / "final_submissions"
FINAL_DIR.mkdir(exist_ok=True)


def read_summary(output_dir):
    sj = output_dir / "summary.json"
    mj = output_dir / "metric_result.json"
    if sj.exists():
        with open(sj) as f:
            s = json.load(f)
        return s
    if mj.exists():
        with open(mj) as f:
            m = json.load(f)
        return {"full_metrics": m,
                "stress_mae": m.get("stress_mae", 9999),
                "overall_mae": m.get("overall_mae", 9999)}
    return None


def main():
    print("=" * 70)
    print("제출 파일 정리")
    print("=" * 70)

    # 모든 submission_output_* 디렉터리 스캔
    output_dirs = sorted(BASE.glob("submission_output_*/"))
    print(f"발견된 출력 폴더: {len(output_dirs)}")

    entries = []
    for odir in output_dirs:
        sub_csv = odir / "submission.csv"
        if not sub_csv.exists():
            continue
        summary = read_summary(odir)
        stress  = summary.get("stress_mae",  9999) if summary else 9999
        overall = summary.get("overall_mae", 9999) if summary else 9999
        version = odir.name.replace("submission_output_", "")
        entries.append({
            "version": version,
            "dir": odir,
            "sub_csv": sub_csv,
            "stress_mae": stress,
            "overall_mae": overall,
        })

    # stress_mae 기준 정렬
    entries.sort(key=lambda x: x["stress_mae"])

    print(f"\n{'순위':>4}  {'버전':40s}  {'stress_mae':10s}  {'overall_mae':10s}")
    print("-" * 72)
    for rank, e in enumerate(entries, start=1):
        print(f"  {rank:2d}  {e['version']:40s}  {e['stress_mae']:10.4f}  {e['overall_mae']:10.4f}")

    # 최상위 후보 복사 (stress_mae 기준 top-5)
    print(f"\n최상위 submission 복사 → {FINAL_DIR}")
    for e in entries[:5]:
        dst = FINAL_DIR / f"{e['version']}_submission.csv"
        shutil.copy(e["sub_csv"], dst)
        print(f"  ✅ {dst.name}  (stress={e['stress_mae']:.4f}, overall={e['overall_mae']:.4f})")

    # 현재 최선 (stress_mae 1위) → best_submission.csv
    if entries:
        best = entries[0]
        shutil.copy(best["sub_csv"], FINAL_DIR / "BEST_submission.csv")
        print(f"\n  🏆 BEST = {best['version']}")
        print(f"     stress_mae  = {best['stress_mae']:.4f}")
        print(f"     overall_mae = {best['overall_mae']:.4f}")

    # 요약 JSON 저장
    summary_out = {
        "rankings": [
            {
                "rank": i + 1,
                "version": e["version"],
                "stress_mae": e["stress_mae"],
                "overall_mae": e["overall_mae"],
            }
            for i, e in enumerate(entries)
        ]
    }
    with open(FINAL_DIR / "rankings.json", "w") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)

    print(f"\n  rankings.json 저장 완료")
    print(f"  BEST_submission.csv = {FINAL_DIR}/BEST_submission.csv")
    print("\n제출 정리 완료 ✅")


if __name__ == "__main__":
    main()
