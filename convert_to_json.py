import os
import json
from typing import List, Dict, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "thai_cyber_pdpa_corpus.txt")
OUT_PATH = os.path.join(BASE_DIR, "data", "processed", "thai_cyber_pdpa_corpus.json")

PRIVACY_KEYWORDS = [
    "ข้อมูลส่วนบุคคล", "ความยินยอม", "เจ้าของข้อมูล", "ประมวลผลข้อมูล",
    "คุ้มครองข้อมูล", "นโยบายความเป็นส่วนตัว", "เหตุละเมิดข้อมูล",
    "ข้อมูลสุขภาพ", "บัตรประชาชน", "หมายเลขโทรศัพท์", "ที่อยู่",
    "ข้อมูลการเดินทาง", "เงินเดือน", "ข้อมูลบัตรเครดิต"
]

CYBER_KEYWORDS = [
    "ระบบคอมพิวเตอร์", "เข้าถึง", "รหัสผ่าน", "แฮกเกอร์", "มัลแวร์",
    "สแปม", "ฐานข้อมูล", "โปรแกรมอันตราย", "เว็บไซต์", "ลิงก์",
    "กล้องวงจรปิด", "บัญชีปลอม", "ข่าวปลอม", "ข้อมูลจราจรทางคอมพิวเตอร์"
]

VIOLATION_KEYWORDS = [
    "โดยไม่ได้รับอนุญาต", "เผยแพร่", "หลอกลวง", "แก้ไขข้อมูล", "ดักรับ",
    "ปลอม", "ขายรายชื่อ", "นำข้อมูล", "ปกปิดตัวตน", "โจมตี", "มิชอบ",
    "หลอกให้", "ลบข้อมูลจราจร", "ใช้ประโยชน์ส่วนตัว", "โพสต์", "ข่มขู่"
]

COMPLIANCE_KEYWORDS = [
    "เข้ารหัส", "แต่งตั้ง", "ประกาศ", "ตอบคำร้อง", "แจ้งเหตุ",
    "กำหนดสิทธิ", "จัดทำบันทึก", "ยืนยันตัวตน", "สำรองข้อมูล",
    "ครบถ้วนตามระยะเวลา", "เก็บข้อมูลส่วนบุคคลเท่าที่จำเป็น"
]

def classify_text(text: str) -> Tuple[str, str, float]:
    has_privacy = any(k in text for k in PRIVACY_KEYWORDS)
    has_cyber = any(k in text for k in CYBER_KEYWORDS)
    has_violation = any(k in text for k in VIOLATION_KEYWORDS)
    has_compliance = any(k in text for k in COMPLIANCE_KEYWORDS)

    if has_compliance and not has_violation:
        return "COMPLIANCE", "low", 0.95
    if has_privacy and has_violation:
        return "PDPA_RISK", "high", 0.90
    if has_cyber and has_violation:
        return "CYBERCRIME_RISK", "high", 0.90
    if has_privacy:
        return "PDPA_CONTEXT", "medium", 0.75
    if has_cyber:
        return "CYBER_CONTEXT", "medium", 0.75
    return "GENERAL", "medium", 0.60

def convert() -> Dict:
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(
            f"ไม่พบไฟล์ข้อมูลต้นทาง: {RAW_PATH}\n"
            f"กรุณาย้ายไฟล์ thai_cyber_pdpa_corpus.txt ไปไว้ที่โฟลเดอร์ data/raw"
        )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    with open(RAW_PATH, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    samples: List[Dict] = []
    for i, text in enumerate(lines, start=1):
        label, severity, confidence = classify_text(text)
        samples.append({
            "id": i,
            "text": text,
            "label": label,
            "severity": severity,
            "confidence": confidence
        })

    output = {
        "metadata": {
            "dataset_name": "thai_cyber_pdpa_corpus",
            "version": "1.0",
            "language": "th",
            "total_samples": len(samples)
        },
        "samples": samples
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"saved: {OUT_PATH}")
    return output

if __name__ == "__main__":
    convert()