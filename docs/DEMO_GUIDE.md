# BugLens AI — discussion & live demo

## افتحي إيه قدام المعيد؟
1. Notebook 01: مصدر الداتا وعدد الـ reports والـ EDA.
2. Notebook 02: كود NLTK الحقيقي: lowercasing، masking، word_tokenize، stop words وlemmatization. Stemming مثال للمقارنة مش جزء إضافي من التنفيذ.
3. Notebook 03: One-hot، BoW، n-grams، co-occurrence، TF-IDF وcosine. الـ vectors موجودة قدامك في المثال.
4. Notebook 04: Word2Vec باستخدام Gensim؛ sg=0 (CBOW) وsg=1 (Skip-gram). المتوسط بيعمل report embedding وده baseline.
5. Notebook 05: نفس Keras Tokenizer بتاع السكشن وpad_sequences. الفرق إن الـ input بتاعنا تقريرين والـ label هو duplicate/nonduplicate مش sentiment.
6. Notebook 06: Sequential (Embedding → SimpleRNN/LSTM/GRU → Dense sigmoid). اعرضي model.fit والـ learning curves.
7. Notebook 07: validation threshold ثم test comparison. متختاريش الموديل بناءً على test بعد ما شفتي النتيجة.

## أسئلة متوقعة
- ليه سيبنا الأرقام؟ error codes وversions مهمين في الـ bugs.
- ليه سيبنا not? كلمة النفي ممكن تغيّر المعنى بالكامل.
- ليه mask للـ emails والـ bug IDs؟ حماية معلومات وتقليل shortcut يكشف إجابة الـ duplicate.
- إيه الفرق بين stemming وlemmatization؟ الأول قواعد قص suffixes؛ التاني dictionary form. استخدمنا التاني فعليًا.
- ليه تكوين pairs؟ كل مثال في supervised classification محتاج تقريرين وlabel. Positive = earlier recorded duplicate. Negative = earlier assumed unrelated report، مش مؤكد 100%.
- ليه سبب ترتيب التقريرين بنفس الطريقة؟ عشان نتيجة compare(A,B) = compare(B,A). بنضيف separator ونثبت padding على 120 token. مفيش Siamese أو Transformer.
- ليه 0 و1؟ 0 للـ padding، 1 للكلمات غير الموجودة في vocabulary. mask_zero=True يخلي الموديل يتجاهل padding.
- RNN hidden state؛ LSTM cell state و3 gates؛ GRU 2 gates. Embedding trainable زي السكشن، Dense sigmoid للـ binary classification، binary crossentropy والـ Adam.
- ليه validation قبل test؟ لاختيار أفضل checkpoint بالـ val_loss والـ threshold بالـ val_F1 بدون تسريب التست.
- ليه الـ TF-IDF ممكن يبقى أفضل؟ المصطلحات التقنية المتطابقة قوية والداتا والـ sequence length محدودين. النتائج حقيقية مش لازم neural model يكسب.
- False positive: shared words مش معناها نفس السبب. اتأكد من الـ source IDs بنفسك. Reciprocal rank: 1/rank لأول duplicate معروف.

## Live demo
- Load historical example ثم Find duplicates. اشرحي الـ score والـ source issue ID والـ shared words. جربي أكثر من method.
- Compare reports: "Thunderbird crashes opening an email attachment" و"Mail attachment causes the application to crash". اقرأي النتيجة الفعلية، مش نتيجة مفترضة.
- Difficult case: "Login succeeds with correct password" vs "Login fails with correct password".
- Empty/nonsense case: التطبيق يعرض input warning/no supported match.
- Evaluation: اشرحي الـ comparison، confusion matrix، وأمثلة الخطأ.
- القرار النهائي للـ QA. مفيش merge أو close تلقائي.
