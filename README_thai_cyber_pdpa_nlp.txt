ชุดนี้เป็นข้อมูลและโค้ดใหม่ทั้งหมดสำหรับทำ NLP ภาษาไทยในหัวข้อ
กฎหมายคอมพิวเตอร์ + คุ้มครองข้อมูลส่วนบุคคล (PDPA)

ไฟล์หลัก
1. thai_cyber_pdpa_corpus.txt
   ข้อความตัวอย่าง 40 บรรทัด

2. thai_cyber_pdpa_corpus.json
   ข้อมูลแบบมี metadata และ label

3. convert_to_json_new.py
   อ่านไฟล์ txt แล้วแปลงเป็น json พร้อม label / severity / confidence

4. thai_cyber_pdpa_nlp_new.py
   โค้ดสาธิตการทำ
   - tokenization
   - TF-IDF
   - keyword frequency
   - entity extraction
   - label distribution

วิธีใช้
1) รัน convert_to_json_new.py
2) รัน thai_cyber_pdpa_nlp_new.py

เหมาะกับงาน
- text classification
- keyword analysis
- simple entity extraction
- ทดลอง pipeline NLP ภาษาไทยเบื้องต้น
