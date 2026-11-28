# RUN GUIDE — كل الكومندس بالترتيب (PowerShell / Windows)

> الكومندس دي إنتي اللي هتشغّليها عندك. مفيش حاجة اتشغلت من ناحيتي.
> لو بتستخدمي Linux/Mac: نفس الأوامر، بس التفعيل `source .venv/bin/activate` والـ `copy` بتبقى `cp`.

## 0) طبّقي التحديثات على المشروع
افردي المشروع (الـ repo) وافتحي PowerShell جواه، وحطي `ragentml_update.zip` جنبه:

```powershell
git checkout -b feature/agent-complete
Expand-Archive -Path ..\ragentml_update.zip -DestinationPath . -Force
git status            # راجعي الملفات اللي اتغيرت
```

## 1) البيئة والمكتبات
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2) اختبار سريع من غير أي خدمات (mock + LLM مزيف) — ابدأي بيه
مش محتاج Ollama ولا Neo4j ولا Chroma ولا موديل ML:
```powershell
python -m pytest tests/test_middleware.py tests/test_memory_auth.py tests/test_agent.py -v 2>&1 | Out-File -Encoding utf8 logs\agent_tests.log
Get-Content logs\agent_tests.log -Tail 30
```
لو في فشل ابعتيلي آخر 40 سطر من `logs\agent_tests.log` وأصلحه.

## 3) جرّبي الشات بالـ mock (تسجيل دخول + ذاكرة شغالين)
محتاجة Ollama شغال بس (الخطوة 4). التجربة:
```powershell
python -m src.app.cli --mock
```
- اختاري `2` لإنشاء حساب، بعدين اكتبي: `Predict my score: I study 20 hours, attendance 90, previous score 80, 1 tutoring session`
- اكتبي `/profile` (هتلاقي القيم اتحفظت) و `/remember I am weak in Calculus` و `/memory`
- اخرجي بـ `exit` وادخلي تاني بنفس الحساب: هيعرفك ويكمل من آخر محادثة.

## 4) Qwen المحلي (Ollama)
```powershell
ollama list                      # شوفي اسم الموديل بالظبط
ollama pull qwen3:4b             # لو مش موجود (أو استخدمي اللي عندك)
copy .env.example .env
notepad .env                     # عدّلي LLM_MODEL = الاسم من ollama list ، و NEO4J_PASSWORD
```
لو الموديل عندك مش qwen3 (مثلًا qwen2.5:7b) اكتبي اسمه في `LLM_MODEL` والباقي زي ما هو.
لازم الموديل يدعم tools (qwen2.5 وqwen3 بيدعموها).

## 5) الموديل والداتا والخدمات الحقيقية
```powershell
git lfs install
git lfs pull                              # موديلات joblib الحقيقية
# نزّلي CSV بتاع Kaggle "Student Performance Factors" في data\raw\ ثم:
python -m src.ml.prepare_data
python -m src.ml.train_model              # أو اكتفي بـ git lfs pull لو الموديلات موجودة

docker compose up -d                      # Neo4j (استني ~30 ثانية أول مرة)
python -m src.graphdb.seed_graph --reset
python -m src.vectordb.build_index        # بيمسح الكولكشن القديم ويبنيه من الأول
```

## 6) اختبار الأدوات الحقيقية وحفظ اللوجات (UTF-8)
```powershell
python -m pytest tests/test_ml_tool.py -v 2>&1 | Out-File -Encoding utf8 logs\ml_tool_tests.log
python -m pytest tests/test_vector_tool.py -v -rs 2>&1 | Out-File -Encoding utf8 logs\vector_tool_tests.log
python -m pytest tests/test_graph_tool.py -v 2>&1 | Out-File -Encoding utf8 logs\graph_tool_tests.log
```

## 7) تشغيل المشروع كامل (الأدوات الحقيقية)
```powershell
python -m src.app.cli
```
سيناريو الديمو (من الـ PDF):
```
I study 5 hours a day with 80% attendance, previous score 70, 2 tutoring sessions. Predict my exam score.
What if I study 8 hours instead?
I am weak in Calculus II, what are the prerequisites and how should I study it?
```
اللوج بيتكتب لوحده في `logs\agent.log` (JSON سطر لكل iteration).

## 8) تسجيل لوج كل سيناريو (للتسليم)
شغّلي السيناريو في الـ CLI وبعدين:
```powershell
Copy-Item logs\agent.log logs\scenario_3_what_if.log
```
وحدّثي عمود Result في `tests/scenarios.md`.
السيناريو 7 (استنفاد الـ 5 iterations) متغطي في `test_iteration_limit_forces_final_answer`، والسيناريو 5 (خطأ أداة) بـ `MOCK_FORCE_ERROR=1`:
```powershell
$env:MOCK_FORCE_ERROR="1"; python -m src.app.cli --mock; Remove-Item Env:MOCK_FORCE_ERROR
```

## أوامر الشات
`/help` `/whoami` `/profile` `/memory` `/remember <نص>` `/forget <id>` `/sessions` `/switch <n>` `/new` `/logout` `exit`

## ملفات لسه عليكم تعملوها يدويًا (محتاجة بيانات أو قرار منكم)
| الموضوع | REQ |
|---------|-----|
| إضافة مستندات (15–30 ملف) وتقليم الطويل منها + `source/license/topic` | 008, 009 |
| ملء `docs/data_sources.md` و `docs/contracts.md` (جدول الـ features موجود في `src/tools/features.py`) | 001, 005, 044 |
| تسجيل نتائج الـ 16 اختبار للـ retrieval في README | 015 |
| commit لاختبارات graph الحقيقية (الملف في الـ repo stubs فقط) | 022 |
| أقسام README الخاصة بالأعضاء 1 و5 و6 + Git rules | 045, 047 |
