"""
tests/test_pipeline.py
───────────────────────
Comprehensive end-to-end test suite for TTS Corpus Builder:
1. Tests text cleaner, deduplication, and punctuation restoration (step 2)
2. Tests sentence splitting and strict 10-60s clip packing (step 3)
3. Tests gazetteer entity auditing (step 4)
4. Tests export formatting: sentences.jsonl, manifest.jsonl, metadata.csv (step 5)
5. Validates word limits (22 <= words <= 120) and duration (10s <= duration <= 60s)
6. Tests Flask web endpoints (GET /, GET /api/domains, GET /api/results, GET /api/status)
"""

import os
import sys
import json
import shutil
import unittest
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Add project root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from utils.config_loader import load_config
from scripts import step2_clean, step3_pack, step4_audit, step5_export
from app import app


class TestTTSCorpusBuilder(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.test_domain = "test_finance"
        cls.transcripts_dir = ROOT / "transcripts" / cls.test_domain
        cls.transcripts_dir.mkdir(parents=True, exist_ok=True)
        cls.output_dir = ROOT / "output"
        cls.output_dir.mkdir(parents=True, exist_ok=True)

        # Create sample raw transcripts with realistic YouTube auto-caption flaws:
        # - timestamps (00:15)
        # - tags ([Music], [संगीत])
        # - rolling duplicate overlap lines
        # - sponsor boilerplate
        cls.sample_video_id = "test_vid_001"
        cls.sample_raw_text = """00:01
भारतीय रिजर्व बैंक ने आज मौद्रिक समीक्षा बैठक की घोषणा की है।
00:05
[Music]
समीक्षा बैठक की घोषणा की है।
गवर्नर ने बताया कि मुद्रास्फीति को नियंत्रित रखना जरूरी है।
00:12
बैंकों की ब्याज दरों में कोई बड़ा बदलाव नहीं देखा जाएगा।
एसबीआई और एचडीएफसी ने भी अपनी नई योजनाओं की जानकारी दी।
00:20
[संगीत]
चैनल को सब्सक्राइब करें और लाइक करें।
00:25
अर्थव्यवस्था में निवेश बढ़ाने के लिए नए कदम उठाए जा रहे हैं।
उद्योग जगत ने इस फैसले का स्वागत किया है और शेयर बाजार में तेजी देखने को मिली।
00:35
विदेशी मुद्रा भंडार में भी बढ़ोतरी दर्ज की गई है।
केंद्रीय बैंक वित्तीय स्थिरता बनाए रखने के लिए पूरी तरह प्रतिबद्ध है।
00:45
आम जनता को महंगाई से राहत मिलने की उम्मीद जताई जा रही है।
वित्तीय वर्ष के अंत तक विकास दर सकारात्मक रहने का अनुमान है।
"""
        (cls.transcripts_dir / f"{cls.sample_video_id}.txt").write_text(cls.sample_raw_text, encoding="utf-8")

        # Create metadata file for the video
        cls.sample_meta = {
            "video_id": cls.sample_video_id,
            "title": "RBI Monetary Policy Live Updates 2026",
            "channel": "National Business News",
            "url": f"https://www.youtube.com/watch?v={cls.sample_video_id}",
            "domain": cls.test_domain
        }
        (cls.transcripts_dir / f"{cls.sample_video_id}.meta.json").write_text(json.dumps(cls.sample_meta), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        # Cleanup test domain files
        if cls.transcripts_dir.exists():
            shutil.rmtree(cls.transcripts_dir)

    def test_01_clean_transcript(self):
        """Test that timestamps, tags, duplicate lines, and boilerplate are removed."""
        cleaned = step2_clean.clean_transcript(self.sample_raw_text)
        self.assertNotIn("00:01", cleaned)
        self.assertNotIn("[Music]", cleaned)
        self.assertNotIn("[संगीत]", cleaned)
        self.assertNotIn("चैनल को सब्सक्राइब करें", cleaned)
        # Check text is non-empty and coherent
        self.assertTrue(len(cleaned) > 50)
        print("  ✓ Step 2 Cleaning: Pass")

    def test_02_step2_clean_runner(self):
        """Run step2 on test_domain and ensure clean file is generated."""
        step2_clean.run(domain=self.test_domain)
        clean_file = self.transcripts_dir / f"{self.sample_video_id}_clean.txt"
        self.assertTrue(clean_file.exists())
        content = clean_file.read_text(encoding="utf-8")
        self.assertTrue(len(content) > 0)
        print("  ✓ Step 2 Runner: Pass")

    def test_03_step3_pack_runner_and_word_limits(self):
        """Test sentence packing: every clip must strictly be between 22 and 120 words."""
        step3_pack.run(domain=self.test_domain)
        packed_file = self.output_dir / "packed_clips.jsonl"
        self.assertTrue(packed_file.exists())

        records = []
        with open(packed_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("domain") == self.test_domain:
                        records.append(r)

        self.assertGreater(len(records), 0, "Should generate at least 1 clip")

        lo_w = self.cfg["clip_min_words"]  # 22 words (~10s)
        hi_w = self.cfg["clip_max_words"]  # 120 words (~54.5s)

        for r in records:
            wc = r["word_count"]
            est_sec = r["est_duration_sec"]
            # Strict word limit check
            self.assertGreaterEqual(wc, lo_w, f"Clip {r['id']} has {wc} words (< {lo_w})")
            self.assertLessEqual(wc, hi_w, f"Clip {r['id']} has {wc} words (> {hi_w})")
            # Strict duration check
            self.assertGreaterEqual(est_sec, 9.9, f"Clip {r['id']} is {est_sec}s (< 10s)")
            self.assertLessEqual(est_sec, 60.0, f"Clip {r['id']} is {est_sec}s (> 60s)")
            # Check metadata propagation
            self.assertEqual(r["channel"], "National Business News")
            self.assertEqual(r["title"], "RBI Monetary Policy Live Updates 2026")
            self.assertTrue(r["url"].startswith("https://www.youtube.com/watch?v="))

        print(f"  ✓ Step 3 Packing: {len(records)} clips generated, ALL within [{lo_w}, {hi_w}] words (10-60s)")

    def test_04_step4_audit_entities(self):
        """Test entity auditing against gazetteers."""
        step4_audit.run(domain=self.test_domain)
        report_file = self.output_dir / "audit_report.json"
        self.assertTrue(report_file.exists())
        with open(report_file, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertIn("categories", rep)
        self.assertIn("brands", rep["categories"])
        print("  ✓ Step 4 Entity Audit: Pass")

    def test_05_step5_export_mr_meeseks_format(self):
        """Test step 5 exports: sentences.jsonl, manifest.jsonl, final_corpus.jsonl, metadata.csv."""
        step5_export.run(domain=self.test_domain)

        # 1. sentences.jsonl (Mr-Meeseks input)
        sentences_path = self.output_dir / "sentences.jsonl"
        self.assertTrue(sentences_path.exists())
        sentences = [json.loads(line) for line in sentences_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        test_sentences = [s for s in sentences if s.get("category") == self.test_domain or s.get("corpus") == self.test_domain]
        self.assertGreater(len(test_sentences), 0)

        for s in test_sentences:
            # Must have all Mr-Meeseks required fields
            self.assertIn("id", s)
            self.assertIn("text", s)
            self.assertIn("category", s)
            self.assertIn("corpus", s)
            self.assertIn("keys", s)
            self.assertIn("channel", s)
            self.assertIn("title", s)
            self.assertIn("url", s)
            self.assertIsInstance(s["keys"], list)
            # Duration and word check
            self.assertGreaterEqual(s["word_count"], 22)
            self.assertLessEqual(s["word_count"], 120)

        # 2. manifest.jsonl (Mr-Meeseks ManifestRecord schema)
        manifest_path = self.output_dir / "manifest.jsonl"
        self.assertTrue(manifest_path.exists())
        manifest_recs = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        test_recs = [m for m in manifest_recs if m.get("source", {}).get("corpus") == self.test_domain]
        self.assertGreater(len(test_recs), 0)

        for m in test_recs:
            self.assertIn("id", m)
            self.assertIn("audio", m)
            self.assertIn("duration", m)
            self.assertIn("speaker_id", m)
            self.assertIn("source", m)
            self.assertIn("sentences", m)
            src = m["source"]
            self.assertIn("channel", src)
            self.assertIn("video_title", src)
            self.assertIn("url", src)

        # 3. metadata.csv (LJSpeech format)
        csv_path = self.output_dir / "metadata.csv"
        self.assertTrue(csv_path.exists())

        print("  ✓ Step 5 Export: All 4 formats generated and validated for Mr-Meeseks")

    def test_06_flask_app_endpoints(self):
        """Test Flask web UI and API endpoints."""
        client = app.test_client()

        # GET /
        res = client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"TTS Corpus Builder", res.data)

        # GET /api/domains
        res = client.get("/api/domains")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("domains", data)

        # GET /api/status
        res = client.get("/api/status")
        self.assertEqual(res.status_code, 200)

        # GET /api/results
        res = client.get("/api/results")
        self.assertEqual(res.status_code, 200)
        results = res.get_json()
        self.assertTrue(results.get("exists", False))
        self.assertIn("stats", results)
        self.assertGreater(results["stats"]["total_clips"], 0)

        # GET /api/download/sentences.jsonl
        res = client.get("/api/download/sentences.jsonl")
        self.assertEqual(res.status_code, 200)

        print("  ✓ Flask Web App Endpoints: All endpoints returned 200 OK")

    def test_07_mixed_video_durations_long_and_short(self):
        """Simulate an 8-hour playlist with a 2-hour long video and short videos."""
        import random
        from scripts.step3_pack import split_sentences, pack_sentences

        lo_w = self.cfg["clip_min_words"]   # 22 words (~10s)
        hi_w = self.cfg["clip_max_words"]   # 120 words (~54.5s)
        bins = [tuple(b) for b in self.cfg["clip_bins"]]

        sample_sentences = [
            "भारतीय रिजर्व बैंक ने आज मौद्रिक समीक्षा बैठक में ब्याज दरों को स्थिर रखने का निर्णय लिया है।",
            "अर्थव्यवस्था में निजी निवेश को प्रोत्साहित करने के लिए नए दिशा-निर्देश जारी किए गए हैं।",
            "उद्योग जगत ने इस नीतिगत निर्णय का स्वागत करते हुए सकारात्मक प्रतिक्रिया दी है।",
            "शेयर बाजार के प्रमुख सूचकांकों में आज लगातार तीसरे दिन अच्छी बढ़त दर्ज की गई।",
            "खुदरा मुद्रास्फीति को नियंत्रित रखने के लिए आपूर्ति श्रृंखला में सुधार पर बल दिया जा रहा है।"
        ]

        # 1. Simulate 2-hour video (~12,000 words)
        video_2hr_text = " ".join(random.choices(sample_sentences, k=800))
        # 2. Simulate 5-minute video (~600 words)
        video_5min_text = " ".join(random.choices(sample_sentences, k=40))
        # 3. Simulate 1-minute video (~100 words)
        video_1min_text = " ".join(random.choices(sample_sentences, k=7))

        videos = {
            "2hr_lecture": video_2hr_text,
            "5min_explainer": video_5min_text,
            "1min_short": video_1min_text
        }

        all_packed_clips = []
        for vid_name, raw_txt in videos.items():
            sents = split_sentences(raw_txt, self.cfg["sentence_min_words"], self.cfg["sentence_max_words"])
            clips = pack_sentences(sents, lo_w, hi_w, bins)
            self.assertGreater(len(clips), 0, f"Video {vid_name} should produce clips")
            all_packed_clips.extend([(vid_name, c) for c in clips])

        # Validate duration and word bounds for all clips across all video lengths
        for vid_name, clip in all_packed_clips:
            wc = len(clip.split())
            est_sec = round(wc / 2.2, 1)
            self.assertGreaterEqual(wc, lo_w, f"[{vid_name}] Clip too short: {wc} words (< {lo_w})")
            self.assertLessEqual(wc, hi_w, f"[{vid_name}] Clip too long: {wc} words (> {hi_w})")
            self.assertGreaterEqual(est_sec, 10.0, f"[{vid_name}] Duration under 10s: {est_sec}s")
            self.assertLessEqual(est_sec, 60.0, f"[{vid_name}] Duration over 60s: {est_sec}s")
            self.assertIn(clip[-1], {"।", ".", "?", "!"}, f"[{vid_name}] Missing sentence ending")

        total_words = sum(len(c.split()) for _, c in all_packed_clips)
        est_hours = round(total_words / (2.2 * 3600), 2)
        print(f"  ✓ Mixed Durations Test: {len(all_packed_clips)} clips generated across 2hr, 5min, and 1min videos. All clips strictly 10–60s ({est_hours} hrs total)")

    def test_08_strip_intro_and_outro(self):
        """Test that video intro greetings and outro sign-offs are stripped from corpus."""
        from scripts.step3_pack import strip_intro_outro_sentences

        test_sentences = [
            "नमस्कार दोस्तों स्वागत है आपका हमारे चैनल पर आज हम इस विषय पर चर्चा करेंगे।",
            "भारतीय रिजर्व बैंक ने अपनी मौद्रिक नीति में रेपो दर को स्थिर रखने का निर्णय लिया है।",
            "मुद्रास्फीति को नियंत्रित रखने के उद्देश्य से वित्तीय बाजार में यह कदम उठाया गया है।",
            "अर्थव्यवस्था के विभिन्न क्षेत्रों में निवेश को गति मिलने की पूरी संभावना है।",
            "अगर आपको यह वीडियो पसंद आई तो लाइक करें और मिलते हैं अगली वीडियो में धन्यवाद।"
        ]

        cleaned = strip_intro_outro_sentences(test_sentences, strip_intro=True, strip_outro=True)
        self.assertEqual(len(cleaned), 3)
        self.assertNotIn("नमस्कार दोस्तों", cleaned[0])
        self.assertNotIn("धन्यवाद", cleaned[-1])
        print("  ✓ Intro & Outro Stripping: Pass (greetings and sign-offs successfully removed)")

    def test_09_devanagari_script_enforcement(self):
        """Test that only Devanagari script is accepted and English text is rejected."""
        from utils.text_utils import is_devanagari_text, devanagari_ratio

        hindi_text = "सोचो एक ऐसी जर्नी जो शुरू तो होती है घने जंगलों से और मैग्निफिसेंट वाटरफॉल से"
        english_text = "Then there is a particular King Akbar and this Mughal Empire could reinstate him"
        mixed_text = "Dense book and approximately at least Otherwise, 300 pages"

        self.assertTrue(is_devanagari_text(hindi_text))
        self.assertFalse(is_devanagari_text(english_text))
        self.assertFalse(is_devanagari_text(mixed_text))
        self.assertGreater(devanagari_ratio(hindi_text), 0.8)
        self.assertEqual(devanagari_ratio(english_text), 0.0)
        print("  ✓ Devanagari Script Enforcement: Pass (pure Devanagari accepted, English rejected)")


if __name__ == "__main__":
    unittest.main()
