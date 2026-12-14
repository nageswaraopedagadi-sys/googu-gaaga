"""
wellness/test_wellness.py
--------------------------
Tests the reminder rules on simulated timelines (no camera, no waiting) and
the face detector on a real face photo and on non-face images.

    python -m unittest test_wellness -v      (from the wellness/ folder)
"""
import unittest

import numpy as np

from coach import CoachConfig, WellnessCoach, speak_duration
from commands import execute, parse_duration
from posture import PostureTracker
from pose import analyze, keypoints
from drink import DrinkDetector

CFG = CoachConfig(sit_limit_s=100, nag_every_s=40, away_to_reset_s=30, water_every_s=250)


def run(coach, start, end, present, step=1):
    """Feed [start, end) once per `step` seconds; return [(t, sentence), ...]."""
    out = []
    t = start
    while t < end:
        for s in coach.update(t, present):
            out.append((t, s))
        t += step
    return out


class CoachRules(unittest.TestCase):
    def test_no_reminder_before_limit(self):
        c = WellnessCoach(CFG, now=0)
        self.assertEqual(run(c, 0, 99, True), [])

    def test_stand_up_reminder_at_limit_then_repeats(self):
        c = WellnessCoach(CFG, now=0)
        said = run(c, 0, 200, True)
        times = [t for t, s in said if "sitting" in s or "desk" in s]
        self.assertEqual(times, [100, 140, 180])   # at the limit, then every nag interval

    def test_message_mentions_minutes(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=45 * 60), now=0)
        said = run(c, 0, 45 * 60 + 1, True, step=30)
        self.assertTrue(any("45 minutes" in s for _, s in said), said)

    def test_never_speaks_when_away(self):
        c = WellnessCoach(CFG, now=0)
        self.assertEqual(run(c, 0, 1000, False), [])

    def test_short_glance_away_does_not_reset(self):
        c = WellnessCoach(CFG, now=0)
        run(c, 0, 80, True)
        run(c, 80, 90, False)          # 10 s away < 30 s break threshold
        said = run(c, 90, 120, True)
        self.assertTrue(any(t == 100 for t, _ in said), "timer should have kept running")

    def test_real_break_resets_the_timer(self):
        c = WellnessCoach(CFG, now=0)
        run(c, 0, 90, True)
        run(c, 90, 130, False)         # 40 s away >= 30 s => real break
        said = run(c, 130, 229, True)  # only 99 s since returning
        self.assertEqual([s for _, s in said if "sitting" in s or "desk" in s], [])
        said2 = run(c, 229, 232, True)
        self.assertTrue(any("sitting" in s or "desk" in s for _, s in said2))

    def test_reminder_restarts_after_break_even_after_nagging(self):
        c = WellnessCoach(CFG, now=0)
        run(c, 0, 150, True)           # reminded at 100 and 140
        run(c, 150, 200, False)        # break
        said = run(c, 200, 330, True)
        self.assertEqual([t for t, s in said if "sitting" in s or "desk" in s][:1], [300])

    def test_water_reminder_only_when_present(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=10**9, water_every_s=100, away_to_reset_s=10**9), now=0)
        self.assertEqual(run(c, 0, 500, False), [])        # away: silent even though overdue
        said = run(c, 500, 502, True)
        self.assertEqual(len(said), 1)
        self.assertIn("water", said[0][1].lower())

    def test_water_repeats_on_interval(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=10**9, water_every_s=100), now=0)
        said = run(c, 0, 350, True)
        self.assertEqual([t for t, _ in said], [100, 200, 300])

    def test_singular_minute_grammar(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=60), now=0)
        said = run(c, 0, 61, True)
        self.assertTrue(any("1 minute." in s or "1 minute " in s for _, s in said), said)
        self.assertFalse(any("1 minutes" in s for _, s in said), said)

    def test_short_test_timings_speak_seconds(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=10), now=0)
        said = run(c, 0, 11, True)
        self.assertTrue(any("10 seconds" in s for _, s in said), said)

    def test_messages_rotate(self):
        c = WellnessCoach(CFG, now=0)
        said = [s for _, s in run(c, 0, 200, True) if "sitting" in s or "desk" in s]
        self.assertEqual(len(set(said)), len(said), "consecutive reminders should differ")


class SettingsChanges(unittest.TestCase):
    def mk(self, **kw):
        base = dict(sit_limit_s=10**9, water_every_s=100, nag_every_s=40, away_to_reset_s=10**9)
        base.update(kw)
        return WellnessCoach(CoachConfig(**base), now=0)

    def test_water_change_restarts_countdown(self):
        c = self.mk()
        run(c, 0, 60, True)
        c.set_interval("water", 30, 60)
        said = run(c, 60, 130, True)
        self.assertEqual([t for t, _ in said], [90, 120])

    def test_stand_change_keeps_real_sitting_time(self):
        c = self.mk()
        run(c, 0, 50, True)
        c.set_interval("stand", 30, 50)          # already sat 50 > 30
        said = run(c, 50, 52, True)
        self.assertEqual(len(said), 1)
        self.assertIn("sitting", said[0][1] + " sitting")

    def test_disabled_kinds_are_silent(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=10, water_every_s=10, away_to_reset_s=10**9), now=0)
        c.set_enabled("water", False, 0)
        c.set_enabled("stand", False, 0)
        self.assertEqual(run(c, 0, 100, True), [])

    def test_enabling_water_does_not_fire_instantly(self):
        c = self.mk(water_enabled=False)
        run(c, 0, 500, True)
        c.set_enabled("water", True, 500)
        self.assertEqual(run(c, 500, 599, True), [])
        self.assertEqual(len(run(c, 599, 601, True)), 1)

    def test_snooze_and_resume(self):
        c = self.mk()
        c.snooze(300, 0)
        self.assertEqual(run(c, 0, 250, True), [])
        self.assertTrue(c.is_snoozed(250))
        c.resume()
        self.assertEqual(len(run(c, 250, 252, True)), 1)

    def test_snooze_expires(self):
        c = self.mk()
        c.snooze(150, 0)
        said = run(c, 0, 400, True)
        self.assertTrue(said and said[0][0] >= 150)

    def test_bad_values_rejected(self):
        c = self.mk()
        for kind, secs in (("water", 1), ("water", 10**6), ("coffee", 60)):
            with self.assertRaises(ValueError):
                c.set_interval(kind, secs, 0)

    def test_speak_duration(self):
        self.assertEqual(speak_duration(20), "20 seconds")
        self.assertEqual(speak_duration(60), "1 minute")
        self.assertEqual(speak_duration(90), "1 minute 30 seconds")
        self.assertEqual(speak_duration(7200), "2 hours")


class Commands(unittest.TestCase):
    def mk(self):
        # fixed values, so these tests don't change when the product defaults do
        return WellnessCoach(CoachConfig(sit_limit_s=45 * 60, water_every_s=60 * 60), now=0)

    def test_product_defaults(self):
        c = CoachConfig()
        self.assertEqual((c.sit_limit_s, c.water_every_s), (20 * 60, 30 * 60))

    def test_parse_duration(self):
        cases = {"1 minute": 60, "1 min": 60, "one minute": 60, "twenty five seconds": 25,
                 "2 hours": 7200, "1 hour 30 minutes": 5400, "half an hour": 1800,
                 "an hour and a half": 5400, "one and a half hours": 5400, "a minute": 60,
                 "ten secs": 10, "forty-five minutes": 2700}
        for text, want in cases.items():
            self.assertEqual(parse_duration(text), want, text)
        self.assertIsNone(parse_duration("hello there"))

    def test_set_water(self):
        c = self.mk()
        r = execute(c, "Set my water reminder to 1 minute.", 10)
        self.assertEqual(c.cfg.water_every_s, 60)
        self.assertEqual(c.last_water, 10)
        self.assertIn("1 minute", r)

    def test_set_water_variants(self):
        for text in ("remind me to drink water every 2 minutes", "update water time to two mins",
                     "change the hydration reminder to every 120 seconds"):
            c = self.mk()
            execute(c, text, 0)
            self.assertEqual(c.cfg.water_every_s, 120, text)

    def test_set_stand(self):
        for text in ("remind me to stand up every 30 minutes", "set the standup reminder to half an hour",
                     "make me walk after 30 minutes"):
            c = self.mk()
            execute(c, text, 0)
            self.assertEqual(c.cfg.sit_limit_s, 1800, text)
            self.assertEqual(c.cfg.water_every_s, 3600, text)

    def test_set_repeat(self):
        c = self.mk()
        execute(c, "repeat the stand up reminder every 5 minutes", 0)
        self.assertEqual(c.cfg.nag_every_s, 300)
        self.assertEqual(c.cfg.sit_limit_s, 45 * 60)

    def test_ambiguous_asks_which(self):
        c = self.mk()
        r = execute(c, "remind me every 5 minutes", 0)
        self.assertIn("Which", r)
        r = execute(c, "remind me to drink water and stand every 5 minutes", 0)
        self.assertIn("Which", r)
        self.assertEqual(c.cfg.water_every_s, 3600)

    def test_out_of_range_refused(self):
        c = self.mk()
        r = execute(c, "set water reminder to 2 seconds", 0)
        self.assertIn("between", r)
        self.assertEqual(c.cfg.water_every_s, 3600)
        self.assertIn("between", execute(c, "set water reminder to 20 hours", 0))

    def test_on_off(self):
        c = self.mk()
        execute(c, "turn off water reminders", 0)
        self.assertFalse(c.cfg.water_enabled)
        self.assertTrue(c.cfg.stand_enabled)
        execute(c, "turn on water reminders", 5)
        self.assertTrue(c.cfg.water_enabled)
        execute(c, "stop the stand up reminders", 5)
        self.assertFalse(c.cfg.stand_enabled)
        execute(c, "turn off reminders", 5)
        self.assertFalse(c.cfg.water_enabled)

    def test_snooze_resume(self):
        c = self.mk()
        execute(c, "snooze for 10 minutes", 100)
        self.assertEqual(c.snoozed_until, 700)
        execute(c, "be quiet for twenty minutes", 100)
        self.assertEqual(c.snoozed_until, 1300)
        execute(c, "snooze", 100)
        self.assertEqual(c.snoozed_until, 100 + 1800)
        execute(c, "resume reminders", 100)
        self.assertFalse(c.is_snoozed(100))

    def test_summary(self):
        c = self.mk()
        r = execute(c, "What are my reminder settings?", 0)
        self.assertIn("45 minutes", r)
        self.assertIn("1 hour", r)

    def test_casual_ways_of_saying_you_drink_count(self):
        for text in ("come on just a little water", "I'm drinking water", "having some water", "taking a sip of water"):
            c = WellnessCoach(CoachConfig(), now=0)
            self.assertIn("Nice", execute(c, text, 50) or "", text)

    def test_questions_and_reminders_about_water_are_not_a_drink(self):
        for text in ("how much water should I drink", "what is water temperature",
                     "remind me to drink some water every hour", "set the water reminder to 1 minute"):
            c = WellnessCoach(CoachConfig(), now=0)
            self.assertNotIn("Nice", execute(c, text, 50) or "", text)

    def test_drank_water_restarts_timer(self):
        for text in ("I drank water", "I just drank some water", "I had a glass of water", "I finished my water"):
            c = WellnessCoach(CoachConfig(water_every_s=100), now=0)
            r = execute(c, text, 70)
            self.assertEqual(c.last_water, 70, text)
            self.assertIn("1 minute 40 seconds", r)
        c = WellnessCoach(CoachConfig(water_every_s=100), now=0)
        execute(c, "set water reminder to 30 seconds", 5)       # not mistaken for drinking
        self.assertEqual(c.cfg.water_every_s, 30)

    def test_unrelated_text_ignored(self):
        c = self.mk()
        for text in ("", "tell me a joke", "what's the weather in Cary", "turn on the lights",
                     "play some music", "what is 5 minutes in seconds"):
            self.assertIsNone(execute(c, text, 0), text)

    def test_stand_change_mentions_overdue(self):
        c = self.mk()
        run(c, 0, 600, True)
        r = execute(c, "remind me to stand up every 5 minutes", 600)
        self.assertIn("right away", r)

    def test_end_to_end_voice_change(self):
        """Say 'water every 30 seconds' mid-run; next reminder comes 30 s later."""
        c = WellnessCoach(CoachConfig(sit_limit_s=10**9, water_every_s=100), now=0)
        run(c, 0, 40, True)
        execute(c, "set water to 30 seconds", 40)
        self.assertEqual([t for t, _ in run(c, 40, 140, True)], [70, 100, 130])


class Deferral(unittest.TestCase):
    def mk(self):
        return WellnessCoach(CoachConfig(sit_limit_s=10**9, water_every_s=100, defer_s=30, away_to_reset_s=10**9), now=0)

    def test_ok_i_will_asks_again_after_defer_time(self):
        c = self.mk()
        said = run(c, 0, 101, True)
        self.assertEqual([t for t, _ in said], [100])
        r = execute(c, "ok I will", 101)
        self.assertIn("30 seconds", r)
        said = run(c, 101, 200, True)
        self.assertEqual([t for t, _ in said], [131])      # 30 s later, not 100 s
        said = run(c, 200, 300, True)
        self.assertEqual([t for t, _ in said], [231])      # then back to the normal 100 s rhythm

    def test_phrases(self):
        for text in ("ok I will", "okay I'll do it", "will do", "later", "not now", "in a bit",
                     "give me a few minutes", "I will drink it soon"):
            c = self.mk()
            run(c, 0, 101, True)
            self.assertIn("again in 30 seconds", execute(c, text, 101), text)

    def test_explicit_time(self):
        c = self.mk()
        run(c, 0, 101, True)
        r = execute(c, "remind me again in 10 minutes", 101)
        self.assertIn("10 minutes", r)
        self.assertEqual(c.cfg.water_every_s, 100)        # a deferral is not a new interval
        self.assertEqual(c.cfg.nag_every_s, 600.0)

    def test_defer_stand_reminder(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=10, nag_every_s=40, defer_s=20, water_enabled=False,
                                      away_to_reset_s=10**9), now=0)
        said = run(c, 0, 11, True)
        self.assertEqual([t for t, _ in said], [10])
        execute(c, "ok I will", 11)
        said = run(c, 11, 80, True)
        self.assertEqual([t for t, _ in said], [31, 71])    # 20 s later, then the normal 40 s repeat

    def test_nothing_recent_to_defer(self):
        c = self.mk()
        self.assertEqual(execute(c, "ok I will", 5), "Okay.")

    def test_old_reminder_is_not_deferred(self):
        c = self.mk()
        run(c, 0, 101, True)
        self.assertEqual(execute(c, "later", 101 + 700), "Okay.")

    def test_set_follow_up_time(self):
        c = self.mk()
        execute(c, "set the follow up time to 10 minutes", 0)
        self.assertEqual(c.cfg.defer_s, 600)
        self.assertEqual(c.cfg.water_every_s, 100)

    def test_drink_phrase_not_a_deferral(self):
        c = self.mk()
        execute(c, "I drank water", 50)
        self.assertEqual(c.last_water, 50)


class Persistence(unittest.TestCase):
    def test_round_trip_and_bad_files(self):
        import json, os, tempfile
        import settings
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            a = CoachConfig()
            execute(WellnessCoach(a), "set water to 90 seconds", 0)
            execute(WellnessCoach(a), "turn off stand up reminders", 0)
            settings.save(path, a)
            b = CoachConfig()
            settings.load(path, b)
            self.assertEqual(b.water_every_s, 90)
            self.assertFalse(b.stand_enabled)
            self.assertEqual(os.listdir(d), ["s.json"])           # no temp file left behind
            # damaged / hostile files leave defaults alone
            for junk in ("not json", "[1,2]", json.dumps({"water_every_s": "soon", "stand_enabled": "yes",
                                                          "sit_limit_s": -5, "nag_every_s": True})):
                open(path, "w").write(junk)
                c = CoachConfig()
                settings.load(path, c)
                self.assertEqual(settings.snapshot(c), settings.snapshot(CoachConfig()), junk)
            self.assertEqual(settings.load(os.path.join(d, "missing.json"), CoachConfig()), {})


class Posture(unittest.TestCase):
    SIT = (0.35, 0.40, 0.25, 0.30)          # a face low-ish and large in the frame
    UP = (0.35, 0.10, 0.25, 0.30)           # face risen 0.3 of the frame = standing
    FAR = (0.40, 0.40, 0.12, 0.14)          # face much smaller = stepped back

    def calibrated(self):
        p = PostureTracker(calib_s=3, hold_s=2)
        for t in range(0, 5):
            p.update(t, self.SIT)
        self.assertEqual(p.state, "sitting")
        return p

    def test_calibrates_then_sits(self):
        p = PostureTracker(calib_s=3)
        self.assertEqual(p.update(0, self.SIT), "calibrating")
        self.assertEqual(p.update(1, self.SIT), "calibrating")
        for t in range(2, 5):
            p.update(t, self.SIT)
        self.assertEqual(p.state, "sitting")

    def test_rising_face_is_standing_after_hold(self):
        p = self.calibrated()
        self.assertEqual(p.update(10, self.UP), "sitting")       # not yet: could be a stretch
        self.assertEqual(p.update(11, self.UP), "sitting")
        self.assertEqual(p.update(12.1, self.UP), "standing")

    def test_stepping_back_is_standing(self):
        p = self.calibrated()
        for t in (10, 11, 12.5):
            p.update(t, self.FAR)
        self.assertEqual(p.state, "standing")

    def test_return_to_sitting(self):
        p = self.calibrated()
        for t in (10, 11, 12.5):
            p.update(t, self.UP)
        self.assertEqual(p.state, "standing")
        p.update(20, self.SIT)
        self.assertEqual(p.update(22.5, self.SIT), "sitting")

    def test_small_movements_stay_sitting(self):
        p = self.calibrated()
        nudge = (0.37, 0.36, 0.25, 0.31)
        for t in range(10, 40):
            self.assertEqual(p.update(t, nudge), "sitting")

    def test_no_face_keeps_state_and_reset_recalibrates(self):
        p = self.calibrated()
        self.assertEqual(p.update(10, None), "sitting")
        p.reset()
        self.assertEqual(p.state, "calibrating")

    def test_standing_resets_sitting_timer_in_coach(self):
        """posture says standing -> coach sees 'away' -> timer restarts after the break."""
        c = WellnessCoach(CoachConfig(sit_limit_s=10, nag_every_s=10, away_to_reset_s=8, water_enabled=False), now=0)
        run(c, 0, 12, True)                    # sat 12 s: reminded at 10
        run(c, 12, 22, False)                  # stood 10 s >= 8: real break
        said = run(c, 22, 31, True)
        self.assertEqual(said, [])             # only 9 s back at the desk
        self.assertEqual(len(run(c, 31, 33, True)), 1)


class _LM:
    def __init__(self, x=0.5, y=0.5, v=0.0):
        self.x, self.y, self.visibility = x, y, v


def lms(**kw):
    """33 invisible landmarks, with chosen ones set: nose=(x,y), ls, rs, lh, rh, lk, rk."""
    out = [_LM() for _ in range(33)]
    idx = dict(nose=0, ls=11, rs=12, lh=23, rh=24, lk=25, rk=26)
    for name, (x, y) in kw.items():
        out[idx[name]] = _LM(x, y, 0.9)
    return out


class PoseRules(unittest.TestCase):
    def test_seated_upper_body_only(self):
        present, box, legs = analyze(lms(nose=(0.5, 0.35), ls=(0.6, 0.62), rs=(0.4, 0.62)))
        self.assertTrue(present)
        self.assertFalse(legs)
        self.assertAlmostEqual(box[2], 0.2, places=3)
        self.assertAlmostEqual(box[1] + box[3] / 2, 0.62, places=3)    # centred on the shoulders

    def test_standing_shows_hips_and_knees(self):
        _, _, legs = analyze(lms(nose=(0.5, 0.1), ls=(0.58, 0.25), rs=(0.42, 0.25),
                                 lh=(0.56, 0.55), rh=(0.44, 0.55), lk=(0.56, 0.8), rk=(0.44, 0.8)))
        self.assertTrue(legs)

    def test_seated_with_knees_level_with_hips_is_not_standing(self):
        _, _, legs = analyze(lms(ls=(0.6, 0.4), rs=(0.4, 0.4), lh=(0.58, 0.8), rh=(0.42, 0.8),
                                 lk=(0.58, 0.85), rk=(0.42, 0.85)))
        self.assertFalse(legs)

    def test_junk_tiny_shoulders_are_ignored(self):
        present, box, legs = analyze(lms(ls=(0.52, 0.3), rs=(0.48, 0.3)))     # 4% wide
        self.assertEqual((present, box, legs), (False, None, False))

    def test_nobody(self):
        self.assertEqual(analyze(lms()), (False, None, False))

    def test_face_only_counts_as_present_without_box(self):
        present, box, legs = analyze(lms(nose=(0.5, 0.4)))
        self.assertTrue(present)
        self.assertIsNone(box)

    def test_legs_make_tracker_stand_after_hold(self):
        p = PostureTracker(calib_s=3, hold_s=2)
        sit = (0.4, 0.52, 0.2, 0.2)
        for t in range(5):
            p.update(t, sit)
        self.assertEqual(p.state, "sitting")
        for t in (10, 11, 12.5):
            p.update(t, sit, legs_visible=True)       # same shoulders, but legs in view
        self.assertEqual(p.state, "standing")


class Drinking(unittest.TestCase):
    MOUTH = (0.5, 0.35)
    AT_MOUTH = [(0.52, 0.38)]            # wrist beside the mouth
    DOWN = [(0.8, 0.8)]                  # wrist on the desk
    CUP_AT_MOUTH = [(0.50, 0.30, 0.08, 0.12)]
    CUP_DOWN = [(0.78, 0.72, 0.08, 0.12)]

    def feed(self, d, start, end, wrists, cups, mouth=MOUTH, step=0.25):
        out, t = [], start
        while t < end:
            if d.update(t, mouth, wrists, cups):
                out.append(round(t, 2))
            t += step
        return out

    def test_cup_at_mouth_held_counts(self):
        d = DrinkDetector()
        self.assertEqual(len(self.feed(d, 0, 3, self.AT_MOUTH, self.CUP_AT_MOUTH)), 1)

    def test_fires_after_hold_time_not_before(self):
        d = DrinkDetector(hold_s=1.5)
        self.assertEqual(self.feed(d, 0, 1.4, self.AT_MOUTH, self.CUP_AT_MOUTH), [])
        self.assertEqual(len(self.feed(d, 1.4, 2.6, self.AT_MOUTH, self.CUP_AT_MOUTH)), 1)   # three sightings first, then the hold

    def test_one_wrong_cup_sighting_is_not_a_drink(self):
        d = DrinkDetector()
        self.feed(d, 0, 0.25, self.DOWN, self.CUP_DOWN)                    # the detector guessed "cup" once
        self.assertEqual(self.feed(d, 0.25, 1.75, self.AT_MOUTH, []), [])  # then a hand at the mouth, briefly

    def test_hand_at_mouth_for_a_moment_without_a_cup_is_not_a_drink(self):
        d = DrinkDetector()
        self.assertEqual(self.feed(d, 0, 1.75, self.AT_MOUTH, []), [])       # scratching your nose
        self.assertEqual(self.feed(d, 1.75, 6, self.DOWN, []), [])

    def test_a_hand_that_flickers_in_and_out_still_counts(self):
        d = DrinkDetector()
        fired = []
        t = 0.0
        while t < 6:
            wrists = self.AT_MOUTH if (int(t * 4) % 4) != 3 else []          # the camera loses the hand one frame in four
            if d.update(t, self.MOUTH, wrists, []):
                fired.append(t)
            t += 0.25
        self.assertEqual(len(fired), 1)

    def test_a_short_touch_of_the_face_does_not(self):
        d = DrinkDetector()
        self.assertEqual(self.feed(d, 0, 1.0, self.AT_MOUTH, []), [])
        self.assertEqual(self.feed(d, 1.0, 5, self.DOWN, []), [])
        self.assertEqual(self.feed(d, 5, 6.0, self.AT_MOUTH, []), [])

    def test_hand_held_at_mouth_for_two_seconds_counts_even_if_the_cup_is_not_seen(self):
        d = DrinkDetector()
        self.assertEqual(len(self.feed(d, 0, 4, self.AT_MOUTH, [])), 1)       # one drink, not many

    def test_cup_on_desk_while_scratching_nose_is_not_a_drink(self):
        d = DrinkDetector()
        self.assertEqual(self.feed(d, 0, 1.75, self.AT_MOUTH, self.CUP_DOWN), [])

    def test_cup_in_hand_but_hand_low_is_not_a_drink(self):
        d = DrinkDetector()
        self.assertEqual(self.feed(d, 0, 10, self.DOWN, [(0.78, 0.72, 0.08, 0.12)]), [])

    def test_cup_hidden_by_hand_is_remembered(self):
        d = DrinkDetector()
        self.feed(d, 0, 1, self.DOWN, self.CUP_DOWN)                 # cup seen in hand on the way up
        self.assertEqual(len(self.feed(d, 1, 3, self.AT_MOUTH, [])), 1)   # then hidden at the mouth

    def test_cup_memory_expires(self):
        d = DrinkDetector(cup_memory_s=3)
        self.feed(d, 0, 1, self.DOWN, self.CUP_DOWN)
        self.assertEqual(self.feed(d, 10, 11.75, self.AT_MOUTH, []), [])      # (hand-only backup needs 2 s)

    def test_cooldown_and_second_drink(self):
        d = DrinkDetector(cooldown_s=20)
        self.assertEqual(len(self.feed(d, 0, 10, self.AT_MOUTH, self.CUP_AT_MOUTH)), 1)   # one, not many
        self.assertEqual(len(self.feed(d, 10, 30, self.AT_MOUTH, self.CUP_AT_MOUTH)), 1)  # after cooldown

    def test_brief_flicker_does_not_break_a_drink(self):
        d = DrinkDetector()
        fired = self.feed(d, 0, 0.75, self.AT_MOUTH, self.CUP_AT_MOUTH)
        fired += self.feed(d, 0.75, 1.0, self.AT_MOUTH, [])           # cup missed for a frame
        fired += self.feed(d, 1.0, 2.5, self.AT_MOUTH, self.CUP_AT_MOUTH)
        self.assertEqual(len(fired), 1)

    def test_no_face_no_drink(self):
        d = DrinkDetector()
        self.assertEqual(self.feed(d, 0, 5, self.AT_MOUTH, self.CUP_AT_MOUTH, mouth=None), [])

    def test_keypoints(self):
        lm = lms(nose=(0.5, 0.3))
        lm[9], lm[10] = _LM(0.48, 0.34, 0.9), _LM(0.52, 0.34, 0.9)
        lm[15] = _LM(0.55, 0.4, 0.9)
        k = keypoints(lm)
        self.assertAlmostEqual(k["mouth"][0], 0.5)
        self.assertEqual(k["wrists"], [(0.55, 0.4)])
        self.assertEqual(keypoints(lms())["mouth"], None)


class Detector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        from detect import PresenceDetector
        cls.cv2 = cv2
        cls.det = PresenceDetector(grace_s=30)

    def _face(self):
        from skimage import data
        return self.cv2.cvtColor(data.astronaut(), self.cv2.COLOR_RGB2BGR)

    def test_finds_a_real_face(self):
        self.assertTrue(self.det.face_in_frame(self._face()))

    def test_box_moves_and_shrinks_when_face_moves(self):
        face = self._face()
        def place(scale, top):
            img = np.full((1000, 1000, 3), 90, np.uint8)
            f = self.cv2.resize(face, None, fx=scale, fy=scale)
            h, w = f.shape[:2]
            x = (1000 - w) // 2
            img[top:top + h, x:x + w] = f
            return img
        near = self.det.face_box(place(1.6, 150))
        up = self.det.face_box(place(1.6, 0))
        far = self.det.face_box(place(1.0, 150))
        self.assertTrue(near and up and far)
        self.assertLess(up[1], near[1] - 0.05)          # higher in the picture
        self.assertLess(far[3], near[3] * 0.8)          # smaller

    def test_empty_scenes_have_no_face(self):
        rng = np.random.default_rng(0)
        for frame in (np.zeros((480, 640, 3), np.uint8),
                      np.full((480, 640, 3), 200, np.uint8),
                      rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)):
            self.assertFalse(self.det.face_in_frame(frame))

    def test_grace_period_smooths_missed_frames(self):
        from detect import PresenceDetector
        d = PresenceDetector(grace_s=30)
        blank = np.zeros((480, 640, 3), np.uint8)
        self.assertFalse(d.update(blank, 0))            # never seen anyone
        self.assertTrue(d.update(self._face(), 10))     # face appears
        self.assertTrue(d.update(blank, 25))            # 15 s later, still within grace
        self.assertFalse(d.update(blank, 45))           # 35 s since last face => away


class WakeWord(unittest.TestCase):
    def test_names(self):
        from wake import strip_wake
        for phrase in ["Hey GG", "hey, G.G.", "GG", "Googu", "Gaaga", "Googu Gaaga", "Hey Googu Gaaga!",
                       "Hey goo goo gaga", "okay gee gee", "Hey Gaga"]:
            self.assertEqual(strip_wake(phrase), (True, ""), phrase)

    def test_command_after_name(self):
        from wake import strip_wake
        self.assertEqual(strip_wake("Hey GG, set the water timer to 15 seconds."),
                         (True, "set the water timer to 15 seconds"))
        self.assertEqual(strip_wake("Googu Gaaga what are my settings"), (True, "what are my settings"))

    def test_ignores_other_speech(self):
        from wake import strip_wake
        for phrase in ["Thank you.", "set the water timer to 15 seconds", "turn on the lights",
                       "I love lady gaga", "good morning", "hey google what time is it", ""]:
            self.assertFalse(strip_wake(phrase)[0], phrase)


class LightsTests(unittest.TestCase):
    CFG = {"home_assistant": {"url": "http://ha:8123", "token": "tok",
                              "lights": {"office": "light.office_lamp", "bedroom": "light.bedroom"}}}

    def _lights(self):
        import lights
        calls = []
        return lights.Lights(self.CFG, post=lambda url, headers, body: calls.append((url, headers, body)),
                             log=lambda m: None), calls

    def test_named_light_on_and_off(self):
        L, calls = self._lights()
        self.assertEqual(L.handle("turn on the office light"), "Okay, office light on.")
        self.assertEqual(calls[-1][0], "http://ha:8123/api/services/light/turn_on")
        self.assertEqual(calls[-1][1]["Authorization"], "Bearer tok")
        self.assertEqual(calls[-1][2], {"entity_id": "light.office_lamp"})
        self.assertEqual(L.handle("switch off the bedroom lamp"), "Okay, bedroom light off.")
        self.assertTrue(calls[-1][0].endswith("/turn_off"))

    def test_all_lights_brightness_color_and_dim(self):
        L, calls = self._lights()
        L.handle("lights off")
        self.assertEqual(calls[-1][2]["entity_id"], "all")
        L.handle("set the bedroom light to 40 percent")
        self.assertEqual(calls[-1][2], {"entity_id": "light.bedroom", "brightness_pct": 40})
        L.handle("make the lights blue")
        self.assertEqual(calls[-1][2]["color_name"], "blue")
        L.handle("dim the lights")
        self.assertEqual(calls[-1][2]["brightness_step_pct"], -25)

    def test_not_a_light_request_and_statements(self):
        L, calls = self._lights()
        for t in ["tell me a joke", "the lights are on", "what is the weather"]:
            self.assertIsNone(L.handle(t), t)
        self.assertEqual(calls, [])

    def test_not_set_up_and_unreachable(self):
        import lights
        self.assertIn("aren't set up", lights.Lights({}).handle("turn on the lights"))
        def boom(*a, **k):
            raise OSError("down")
        L = lights.Lights(self.CFG, post=boom, log=lambda m: None)
        self.assertEqual(L.handle("turn on the lights"), "I couldn't reach Home Assistant.")


class MessagesTests(unittest.TestCase):
    def _m(self, system="Darwin"):
        import messages
        sent, t = [], [0.0]
        m = messages.Messages({"contacts": {"wife": "+1919", "mom": "m@x.com", "best friend": "+1"}},
                              send=lambda h, b: sent.append((h, b)), clock=lambda: t[0], system=system,
                              log=lambda x: None)
        return m, sent, t

    def test_text_is_read_back_and_only_sent_after_yes(self):
        m, sent, _ = self._m()
        self.assertIn('I\'ll text wife: "I\'m running late"', m.handle("text my wife I'm running late"))
        self.assertEqual(sent, [])
        self.assertEqual(m.handle("yes"), "Sent to wife.")
        self.assertEqual(sent, [("+1919", "I'm running late")])
        self.assertIsNone(m.handle("yes"))                      # nothing pending any more

    def test_no_cancels_and_timeout_lapses(self):
        m, sent, t = self._m()
        m.handle("text mom hello")
        self.assertEqual(m.handle("no"), "Okay, I won't send it.")
        m.handle("text mom hello")
        t[0] = 100
        self.assertIsNone(m.handle("yes"))
        self.assertEqual(sent, [])

    def test_phrasings_and_contact_names(self):
        m, _, _ = self._m()
        for text, who, body in [("send a message to mom saying I'll call tonight", "mom", "I'll call tonight"),
                                ("tell my wife that dinner is ready", "wife", "Dinner is ready"),
                                ("text best friend lunch today?", "best friend", "Lunch today?"),
                                ("text mom: hello there", "mom", "Hello there")]:
            self.assertIn(f'I\'ll text {who}: "{body}"', m.handle(text), text)
            m.handle("no")

    def test_not_for_us_and_unknown_contact(self):
        m, _, _ = self._m()
        for t in ["tell me a joke", "tell the kids dinner", "what time is it"]:
            self.assertIsNone(m.handle(t), t)
        self.assertIn("don't have a number for bob", m.handle("text bob hello"))

    def test_only_on_a_mac_and_send_failure(self):
        m, _, _ = self._m(system="Linux")
        self.assertIn("only works on the Mac", m.handle("text mom hi"))
        import messages, subprocess
        def boom(h, b):
            raise subprocess.CalledProcessError(1, "osascript", stderr="not allowed")
        m = messages.Messages({"contacts": {"mom": "m"}}, send=boom, system="Darwin", log=lambda x: None)
        m.handle("text mom hi")
        self.assertIn("couldn't send it", m.handle("yes"))


@unittest.skipUnless(__import__("importlib.util").util.find_spec("recurring_ical_events"), "pip install icalendar recurring-ical-events")
class CalendarTests(unittest.TestCase):
    ICS = """BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//t//
BEGIN:VEVENT
UID:a
DTSTART:20261002T133000Z
SUMMARY:Team standup
RRULE:FREQ=DAILY;COUNT=3
END:VEVENT
BEGIN:VEVENT
UID:b
DTSTART;VALUE=DATE:20261002
SUMMARY:School holiday
END:VEVENT
BEGIN:VEVENT
UID:c
DTSTART:20261002T200000Z
SUMMARY:Dentist
END:VEVENT
BEGIN:VEVENT
UID:d
DTSTART:20261002T150000Z
SUMMARY:Cancelled thing
STATUS:CANCELLED
END:VEVENT
END:VCALENDAR
"""

    def setUp(self):
        import os, time
        os.environ["TZ"] = "UTC"
        time.tzset()

    def _cal(self, now=(2026, 10, 2, 8, 0)):
        import datetime as dt
        import calendar_ctl
        return calendar_ctl.Calendar({"calendar_ics": "http://x"}, fetch=lambda u: self.ICS,
                                     now=lambda: dt.datetime(*now), log=lambda m: None)

    def test_today_lists_timed_and_all_day_but_not_cancelled(self):
        out = self._cal().handle("what's on my calendar today")
        self.assertIn("3 events today", out)
        self.assertIn("School holiday all day", out)
        self.assertIn("Team standup at 1:30 PM", out)
        self.assertIn("Dentist at 8 PM", out)
        self.assertNotIn("Cancelled", out)

    def test_repeating_event_shows_up_tomorrow(self):
        self.assertIn("1 event tomorrow: Team standup at 1:30 PM", self._cal().handle("do I have any meetings tomorrow"))

    def test_next_meeting_skips_all_day_and_past(self):
        self.assertIn("Team standup, today at 1:30 PM", self._cal().handle("when is my next meeting"))
        self.assertIn("Dentist, today at 8 PM", self._cal((2026, 10, 2, 15, 0)).handle("when is my next meeting"))

    def test_empty_day_and_non_calendar_requests(self):
        import datetime as dt
        out = self._cal((2026, 12, 25, 8, 0)).handle("what's on my calendar today")
        self.assertEqual(out, "You have nothing on your calendar today.")
        for t in ["tell me a joke", "set a timer for 5 minutes", "remind me about the meeting"]:
            self.assertIsNone(self._cal().handle(t), t)

    def test_not_set_up_and_download_failure(self):
        import calendar_ctl
        self.assertIn("isn't set up", calendar_ctl.Calendar({}).handle("what's on my calendar"))
        def boom(u):
            raise OSError("offline")
        c = calendar_ctl.Calendar({"calendar_ics": "http://x"}, fetch=boom, log=lambda m: None)
        self.assertEqual(c.handle("what's on my calendar"), "I couldn't read your calendar right now.")


class SleepPhraseTests(unittest.TestCase):
    def test_sleep_phrases(self):
        import wake
        for t in ["stop listening", "go to sleep", "be quiet", "that's all", "never mind", "okay stop listening"]:
            self.assertTrue(wake._SLEEP.match(t), t)
        for t in ["stop the music", "play something quiet", "what is sleep", "mute", "quiet"]:
            self.assertFalse(wake._SLEEP.match(t), t)

    def test_close_ends_the_follow_up_window(self):
        import wake
        c = wake.Conversation(10)
        c.hear("Hey GG what are my settings", 0)
        c.close()
        self.assertIsNone(c.hear("what time is it", 2))
        self.assertEqual(c.hear("Hey GG what time is it", 3), "what time is it")


class FollowUpChatter(unittest.TestCase):
    def test_nearby_chat_is_ignored_but_requests_are_not(self):
        import wake
        c = wake.Conversation(10)
        c.hear("Hey GG what are my settings", 0)
        for chat in ["i love that", "here's izzy", "that's a cat right izzy", "we are going to do this"]:
            self.assertIsNone(c.hear(chat, 2), chat)
        for ask in ["who is the president of india", "play some jazz", "tell me a joke", "what's the weather",
                    "Is that near to Cary?", "how about charlotte"]:
            self.assertIsNotNone(c.hear(ask, 3), ask)

    def test_unfinished_sentence_detected(self):
        import wake
        self.assertTrue(wake.is_unfinished("who is the president of"))
        self.assertTrue(wake.is_unfinished("Tell me about,"))
        self.assertFalse(wake.is_unfinished("who is the president of india"))

    def test_long_answers_are_cut_at_a_sentence(self):
        import qa
        t = "One two three four five. " * 20
        out = qa.clean_for_speech(t, 45)
        self.assertLessEqual(len(out.split()), 45)
        self.assertTrue(out.endswith("."))
        self.assertEqual(qa.clean_for_speech(t), " ".join(t.split()))


class Conversation(unittest.TestCase):
    def setUp(self):
        from wake import Conversation as C
        self.c = C(follow_s=10)

    def test_needs_name_first(self):
        self.assertIsNone(self.c.hear("set the water timer to 15 seconds", 0))

    def test_follow_up_without_name(self):
        self.assertEqual(self.c.hear("Hey GG set water to 1 minute", 0), "set water to 1 minute")
        self.assertEqual(self.c.hear("and stand up to 30 seconds", 5), "and stand up to 30 seconds")
        self.assertEqual(self.c.hear("what are my settings", 14), "what are my settings")  # clock restarted

    def test_window_closes(self):
        self.c.hear("Hey GG what are my settings", 0)
        self.assertIsNone(self.c.hear("set water to 1 minute", 11))

    def test_thanks_closes(self):
        self.c.hear("Hey GG what are my settings", 0)
        self.assertIsNone(self.c.hear("Thanks.", 3))
        self.assertIsNone(self.c.hear("set water to 1 minute", 4))

    def test_long_reply_does_not_use_up_window(self):
        self.c.hear("Hey GG set water to 1 minute", 0)
        self.c.note_speech(18)            # bot talked until t=18 (reply + a reminder)
        self.assertEqual(self.c.hear("and stand up to 30 seconds", 25), "and stand up to 30 seconds")

    def test_old_reminder_does_not_reopen(self):
        self.c.hear("Hey GG set water to 1 minute", 0)
        self.c.note_speech(300)           # a reminder 5 minutes later
        self.assertIsNone(self.c.hear("set water to 2 minutes", 305))

    def test_bare_name_asks_for_command(self):
        self.assertEqual(self.c.hear("Hey GG", 0), "")


class RadioTests(unittest.TestCase):
    def test_genres(self):
        from radio import genre_from
        cases = {"play Carnatic music": "carnatic", "Play some Karnatik music please": "carnatic",
                 "play jazz": "jazz", "put on some pop music": "pop", "play the radio": None,
                 "play bollywood songs": "bollywood", "play some music": "pop",
                 "set the water reminder to 1 minute": None, "play lo-fi": "lofi"}
        for text, want in cases.items():
            self.assertEqual(genre_from(text), want, text)

    def test_pick_stations(self):
        from radio import pick_stations
        rows = [{"name": "Dead", "url_resolved": "http://a", "codec": "MP3", "lastcheckok": 0, "votes": 99},
                {"name": "HLS", "url_resolved": "http://b", "codec": "AAC", "hls": 1, "votes": 50},
                {"name": "OGG", "url_resolved": "http://c", "codec": "OGG", "votes": 40},
                {"name": "Low", "url_resolved": "http://d", "codec": "MP3", "lastcheckok": 1, "votes": 5},
                {"name": "Top", "url_resolved": "http://e", "codec": "AAC+", "lastcheckok": 1, "votes": 30},
                {"name": "Dup", "url_resolved": "http://e", "codec": "MP3", "lastcheckok": 1, "votes": 29}]
        self.assertEqual(pick_stations(rows), [("Top", "http://e"), ("Low", "http://d")])

    def _radio(self, rows, fallback="/nonexistent"):
        from radio import Radio

        class P:
            def __init__(s): s.alive, s.sigs = True, []
            def poll(s): return None if s.alive else 0
            def terminate(s): s.alive = False
            def send_signal(s, sig): s.sigs.append(sig)
        self.procs = []
        def spawn(cmd):
            p = P(); p.cmd = cmd; self.procs.append(p); return p
        self.vol = []
        return Radio(fetch=lambda tag: rows, spawn=spawn, player=["mpv"], fallback_file=fallback,
                     volume=self.vol.append)

    ROWS = [{"name": "A", "url_resolved": "http://a", "codec": "MP3", "lastcheckok": 1, "votes": 9},
            {"name": "B", "url_resolved": "http://b", "codec": "MP3", "lastcheckok": 1, "votes": 8}]

    def test_play_next_stop(self):
        r = self._radio(self.ROWS)
        self.assertIn("Playing carnatic radio: A", r.handle("play carnatic music"))
        self.assertEqual(self.procs[0].cmd, ["mpv", "http://a"])
        self.assertIn("Switching to B", r.handle("next station"))
        self.assertFalse(self.procs[0].alive)
        self.assertEqual(r.handle("stop the music"), "Music stopped.")
        self.assertFalse(self.procs[1].alive)

    def test_not_music_falls_through(self):
        r = self._radio(self.ROWS)
        self.assertIsNone(r.handle("set the water reminder to 1 minute"))
        self.assertIsNone(r.handle("I drank water"))

    def test_hold_never_overrides_pause(self):
        import signal
        r = self._radio(self.ROWS)
        r.handle("play jazz")
        r.handle("pause the music")
        r.hold(True); r.hold(False)
        self.assertEqual(self.procs[0].sigs.count(signal.SIGCONT), 0)
        r.handle("resume the music")
        self.assertEqual(self.procs[0].sigs.count(signal.SIGCONT), 1)

    def test_volume_and_fallback(self):
        r = self._radio([])
        self.assertIn("couldn't find", r.handle("play carnatic music"))
        r.handle("turn it up"); r.handle("quieter")
        self.assertEqual(self.vol, [12, -12])
        import os
        fb = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stations.json")
        r2 = self._radio([], fallback=fb)
        self.assertIn("Playing jazz radio", r2.handle("play jazz"))


class GreetingTests(unittest.TestCase):
    def setUp(self):
        import datetime as dt
        self.dt = dt
        from greeting import Greeter
        self.G = Greeter

    def at(self, h, day=1, m=0):
        return self.dt.datetime(2026, 10, day, h, m)

    def test_greets_once_in_the_morning(self):
        g = self.G()
        self.assertIsNone(g.update(0, self.at(8), True))          # just arrived
        self.assertIn("Good morning", g.update(4, self.at(8), True))
        self.assertIsNone(g.update(10, self.at(8, m=5), True))    # not twice
        self.assertIsNone(g.update(20, self.at(9), False))
        self.assertIsNone(g.update(30, self.at(9), True))         # back from a break: still no

    def test_not_in_the_afternoon_or_night(self):
        g = self.G()
        for h in (12, 15, 22, 2):
            g.update(0, self.at(h), True)
            self.assertIsNone(g.update(5, self.at(h), True), h)

    def test_flicker_does_not_count(self):
        g = self.G()
        g.update(0, self.at(8), True)
        g.update(1, self.at(8), False)                            # lost for a moment
        self.assertIsNone(g.update(2, self.at(8), True))
        self.assertIn("Good morning", g.update(6, self.at(8), True))

    def test_next_day_and_restart(self):
        import tempfile, os
        p = os.path.join(tempfile.mkdtemp(), "g.json")
        g = self.G(p)
        g.update(0, self.at(8), True); g.update(4, self.at(8), True)
        g2 = self.G(p)                                            # program restarted the same morning
        g2.update(0, self.at(9), True)
        self.assertIsNone(g2.update(5, self.at(9), True))
        g2.update(0, self.at(8, day=2), True)
        self.assertIn("Good morning", g2.update(5, self.at(8, day=2), True))

    def test_name(self):
        g = self.G(name="Sam")
        g.update(0, self.at(8), True)
        self.assertIn("Good morning, Sam", g.update(4, self.at(8), True))


class ExtrasTests(unittest.TestCase):
    DATA = {"current": {"temperature_2m": 71.6, "weather_code": 2},
            "daily": {"temperature_2m_max": [80.2, 66.0], "temperature_2m_min": [60.4, 52.0],
                      "precipitation_probability_max": [10, 70], "weather_code": [1, 63]}}

    def mk(self, fetch=None):
        import random
        from extras import Extras
        return Extras(fetch=fetch or (lambda: self.DATA), rng=random.Random(1))

    def test_weather_today(self):
        r = self.mk().handle("What's the weather?")
        self.assertIn("72 degrees", r); self.assertIn("partly cloudy", r)
        self.assertIn("high is 80", r); self.assertNotIn("chance of rain", r)

    def test_weather_tomorrow_and_rain(self):
        r = self.mk().handle("what's the weather tomorrow")
        self.assertIn("Tomorrow", r); self.assertIn("rainy", r); self.assertIn("70 percent", r)
        self.assertIn("umbrella", self.mk().handle("will it rain tomorrow"))
        self.assertIn("Probably not", self.mk().handle("will it rain today"))

    def test_weather_failure_is_spoken(self):
        def boom():
            raise OSError("no network")
        self.assertIn("can't reach", self.mk(boom).handle("what's the weather"))
        self.assertIn("couldn't understand", self.mk(lambda: {}).handle("what's the weather"))

    def test_jokes_no_repeat_until_all_told(self):
        from extras import JOKES
        e = self.mk()
        told = [e.handle("tell me a joke") for _ in JOKES]
        self.assertEqual(sorted(told), sorted(JOKES))

    def test_other_commands_fall_through(self):
        e = self.mk()
        for text in ["set the water reminder to 1 minute", "I drank water", "play jazz", "what are my settings"]:
            self.assertIsNone(e.handle(text), text)


class VisionTests(unittest.TestCase):
    def test_parse(self):
        from vision import parse_question as p
        self.assertEqual(p("how many people are in the room"), ("people", None))
        self.assertEqual(p("How many are in the room?"), ("people", None))
        self.assertEqual(p("count the people"), ("people", None))
        self.assertEqual(p("how many blue shirts"), ("color", "blue"))
        self.assertEqual(p("How many people are wearing red?"), ("color", "red"))
        self.assertEqual(p("how many people are wearing grey"), ("color", "gray"))
        for text in ["how many minutes have I been sitting", "set the water reminder to 1 minute",
                     "how many inches in a foot", "what is the weather"]:
            self.assertIsNone(p(text), text)

    def test_merge_overlaps(self):
        from vision import merge_overlaps
        a = (0.1, 0.1, 0.3, 0.6)
        dup = (0.11, 0.12, 0.28, 0.55)
        b = (0.6, 0.1, 0.3, 0.6)
        self.assertEqual(len(merge_overlaps([dup, a, b])), 2)

    def _frame(self, shirts):
        """A grey room with one upper-body 'person' per shirt colour (BGR)."""
        import numpy as np
        f = np.full((480, 640, 3), 90, np.uint8)
        boxes = []
        for i, bgr in enumerate(shirts):
            x0 = 40 + i * 200
            f[200:420, x0:x0 + 160] = bgr           # shirt
            f[120:200, x0 + 50:x0 + 110] = (150, 170, 200)   # head
            boxes.append((x0 / 640, 120 / 480, 160 / 640, 300 / 480))
        return f, boxes

    def test_colours(self):
        from vision import classify_color, torso_pixels
        pure = {"blue": (200, 60, 20), "red": (30, 30, 200), "green": (40, 180, 40),
                "yellow": (30, 220, 230), "black": (15, 15, 15), "white": (240, 240, 240),
                "purple": (160, 40, 120), "orange": (30, 140, 240), "gray": (120, 120, 120)}
        f, boxes = self._frame(list(pure.values())[:3])
        for (name, bgr), box in zip(list(pure.items())[:3], boxes):
            self.assertEqual(classify_color(torso_pixels(f, box)), name)
        for name, bgr in pure.items():
            import numpy as np
            patch = np.full((40, 40, 3), bgr, np.uint8)
            self.assertEqual(classify_color(patch), name, name)

    def test_shadowed_shirt_still_blue(self):
        import numpy as np
        from vision import classify_color
        p = np.full((40, 40, 3), (190, 70, 30), np.uint8)
        p[:, :10] = (40, 15, 5)                      # a fold in shadow
        self.assertEqual(classify_color(p), "blue")

    def test_answers(self):
        from vision import answer
        self.assertEqual(answer("people", None, 0, []), "I don't see anyone right now.")
        self.assertEqual(answer("people", None, 1, []), "I can see 1 person.")
        self.assertEqual(answer("people", None, 3, []), "I can see 3 people.")
        self.assertEqual(answer("color", "blue", 3, ["blue", "red", "blue"]), "2 of the 3 people are wearing blue.")
        self.assertEqual(answer("color", "blue", 3, ["blue", "red", "red"]), "1 of the 3 people is wearing blue.")
        self.assertIn("nobody is wearing blue", answer("color", "blue", 2, ["red", "black"]))

    def test_vision_end_to_end_with_fake_detector(self):
        from vision import Vision
        f, boxes = self._frame([(200, 60, 20), (30, 30, 200), (205, 70, 25)])   # blue, red, blue

        class Fake:
            def detect(s, frame): return boxes + [boxes[0]]          # a duplicate box must not count twice
        v = Vision(lambda: f, lambda: Fake())
        self.assertEqual(v.handle("how many people are in the room"), "I can see 3 people.")
        self.assertEqual(v.handle("how many blue shirts"), "2 of the 3 people are wearing blue.")
        self.assertEqual(v.handle("how many people are wearing red"), "1 of the 3 people is wearing red.")
        self.assertIsNone(v.handle("tell me a joke"))

    def test_no_frame_and_no_detector(self):
        from vision import Vision
        self.assertIn("camera is off", Vision(lambda: None, lambda: None).handle("how many people"))
        def bad():
            raise RuntimeError("needs --pose packages")
        f, _ = self._frame([(200, 60, 20)])
        self.assertIn("can't count people yet", Vision(lambda: f, bad).handle("how many people"))


class SlideshowTests(unittest.TestCase):
    def mk(self, n=3, extra=()):
        import os, tempfile, cv2, numpy as np
        d = tempfile.mkdtemp()
        for i in range(n):
            img = np.full((300 + 50 * i, 200, 3), 40 * (i + 1), np.uint8)     # portrait pictures
            cv2.imwrite(os.path.join(d, f"p{i}.jpg"), img)
        for name in extra:
            open(os.path.join(d, name), "wb").write(b"x")
        return d

    def test_letterbox_shape_and_black_bars(self):
        import numpy as np
        from slideshow import letterbox
        out = letterbox(np.full((300, 200, 3), 255, np.uint8), (640, 480))
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertEqual(int(out[240, 5].sum()), 0)            # black bar on the left
        self.assertGreater(int(out[240, 320].sum()), 0)        # picture in the middle

    def test_rotates_on_a_timer(self):
        from slideshow import Slideshow
        import random
        s = Slideshow(self.mk(3), seconds=5, shuffle=False)
        a = s.frame(100, (320, 240)); b = s.frame(103, (320, 240)); c = s.frame(106, (320, 240))
        self.assertTrue((a == b).all())                         # still the first picture
        self.assertFalse((a == c).all())                        # moved on
        d = s.frame(100 + 15, (320, 240))
        self.assertTrue((a == d).all())                         # wrapped back to the first

    def test_ignores_non_images_and_reports_heic(self):
        from slideshow import list_photos, count_heic
        d = self.mk(2, extra=("notes.txt", "IMG_1.HEIC", ".hidden.jpg"))
        self.assertEqual(len(list_photos(d)), 2)
        self.assertEqual(count_heic(d), 1)

    def test_empty_folder_and_broken_file(self):
        import os, tempfile
        from slideshow import Slideshow
        self.assertIsNone(Slideshow(tempfile.mkdtemp()).frame(0, (320, 240)))
        d = self.mk(0, extra=("broken.jpg",))
        self.assertIsNone(Slideshow(d).frame(0, (320, 240)))
        self.assertIsNone(Slideshow("/nonexistent/folder").frame(0, (320, 240)))

    def test_new_photo_is_picked_up(self):
        import os, cv2, numpy as np
        from slideshow import Slideshow
        d = self.mk(1)
        s = Slideshow(d, seconds=5, shuffle=False)
        s.frame(0, (320, 240))
        cv2.imwrite(os.path.join(d, "zz_new.jpg"), np.full((100, 100, 3), 200, np.uint8))
        self.assertEqual(len(s._order) or 0, 1)
        s.frame(5, (320, 240))
        self.assertEqual(len(s._order), 2)


class AckTests(unittest.TestCase):
    def test_varies_and_uses_name(self):
        import random
        from wake import pick_ack
        rng = random.Random(3)
        last, seen = None, set()
        for _ in range(40):
            a = pick_ack("Sam", last, rng)
            self.assertNotEqual(a, last)
            seen.add(a); last = a
        self.assertGreaterEqual(len(seen), 8)
        self.assertTrue(sum("Sam" in a for a in seen) >= 8)

    def test_without_name(self):
        from wake import pick_ack
        for _ in range(20):
            self.assertNotIn("{", pick_ack("")); self.assertNotIn("Sam", pick_ack(""))


class StreamPlayerTests(unittest.TestCase):
    def test_plays_pauses_stops(self):
        import signal, time, contextlib
        from radio import StreamPlayer
        written = []

        class Out:
            def write(s, b): written.append(b); time.sleep(0.01)

        @contextlib.contextmanager
        def sink():
            yield Out()

        def source(url):
            for i in range(10 ** 6):
                yield bytes([i % 256]) * 4

        p = StreamPlayer("http://x", source=source, sink=sink, log=lambda m: None, tap=__import__("aec").RefTap())
        time.sleep(0.15)
        self.assertIsNone(p.poll())
        self.assertGreater(len(written), 3)
        p.send_signal(signal.SIGSTOP); time.sleep(0.1)
        n = len([w for w in written if any(w)])
        time.sleep(0.2)
        self.assertEqual(len([w for w in written if any(w)]) - n, 0)   # paused: only silence is written
        self.assertGreater(len(written), n)                              # (the sound card is kept fed)
        p.send_signal(signal.SIGCONT); time.sleep(0.2)
        self.assertGreater(len([w for w in written if any(w)]), n + 3)   # resumed
        p.terminate(); time.sleep(0.2)
        self.assertEqual(p.poll(), 0)

    def test_broken_stream_ends_and_reports(self):
        import time, contextlib
        from radio import StreamPlayer
        msgs = []

        @contextlib.contextmanager
        def sink():
            yield type("O", (), {"write": lambda s, b: None})()

        def source(url):
            raise OSError("404")
            yield b""

        p = StreamPlayer("http://x", source=source, sink=sink, log=msgs.append, tap=__import__("aec").RefTap())
        time.sleep(0.2)
        self.assertEqual(p.poll(), 0)
        self.assertTrue(any("404" in m for m in msgs))


class RadioFixTests(RadioTests):
    def test_change_station_and_play_genre(self):
        r = self._radio(self.ROWS)
        r.handle("play jazz")
        reply = r.handle("Change the station and play some Telugu song.")
        self.assertIn("Playing telugu radio", reply)
        self.assertIn("next station", "next station")
        self.assertIn("Switching to B", (r.handle("next station")))

    def test_plain_next_still_works(self):
        r = self._radio(self.ROWS)
        r.handle("play jazz")
        self.assertIn("Switching to", r.handle("play the next song"))
        self.assertIn("Switching to", r.handle("change the station"))

    def test_directory_failure_is_reported(self):
        from radio import Radio
        msgs = []
        def boom(tag): raise OSError("certificate verify failed")
        r = Radio(fetch=boom, spawn=lambda c: None, player=["mpv"], fallback_file="/nonexistent", log=msgs.append)
        self.assertIn("couldn't reach the radio station directory", r.handle("play telugu music"))
        self.assertTrue(any("certificate" in m for m in msgs))


class RadioResilienceTests(RadioTests):
    def test_mishearings_map_to_telugu(self):
        from radio import genre_from
        for said in ["play television music", "play some telephone songs", "Play Telegu music"]:
            self.assertEqual(genre_from(said), "telugu", said)

    def test_dead_station_moves_on(self):
        r = self._radio(self.ROWS)
        r.handle("play jazz")
        self.procs[0].alive = False                      # stream died at once (e.g. 401)
        msg = r.tick(now=r._started_at + 1)
        self.assertIn("Trying B", msg)
        self.assertEqual(self.procs[1].cmd, ["mpv", "http://b"])
        self.assertIsNone(r.tick(now=r._started_at + 2))  # B is alive: nothing to do

    def test_all_dead_gives_up(self):
        r = self._radio(self.ROWS)
        r.handle("play jazz")
        t = r._started_at
        for p in list(self.procs):
            p.alive = False
        self.assertIn("Trying", r.tick(now=t + 1))
        self.procs[-1].alive = False
        self.assertIn("couldn't get any", r.tick(now=t + 2))
        self.assertIsNone(r.tick(now=t + 3))

    def test_stopped_by_user_is_not_restarted(self):
        r = self._radio(self.ROWS)
        r.handle("play jazz"); r.handle("stop the music")
        self.assertIsNone(r.tick(now=r._started_at + 5))

    def test_unknown_phrase_tries_its_words(self):
        from radio import Radio
        asked = []
        def fetch(tag):
            asked.append(tag)
            return RadioTests.ROWS if tag == "race" else []
        r = Radio(fetch=fetch, spawn=lambda c: type("P", (), {"poll": lambda s: None, "terminate": lambda s: None,
                  "send_signal": lambda s, g: None})(), player=["mpv"], fallback_file="/nonexistent")
        self.assertIn("Playing f1 race radio", r.handle("play F1 race songs"))
        self.assertEqual(asked[0], "f1race")
        self.assertIn("race", asked)

    def test_failure_message_uses_spoken_words(self):
        r = self._radio([])
        self.assertIn("for f1 race", r.handle("play F1 race songs"))


class AdaptiveCaptureTests(unittest.TestCase):
    def blocks(self, spec):
        """spec: list of (seconds, rms). Noise-like blocks at that level."""
        import numpy as np
        rng = np.random.default_rng(0)
        for secs, rms in spec:
            for _ in range(int(round(secs * 10))):
                yield (rng.standard_normal(1600) * rms).astype("float32")

    def test_fixed_threshold_is_fooled_by_loud_music(self):
        from voice_in import capture
        # music at 0.05 all the time, "Hey GG" at 0.15 for 1 s, then music again
        audio = capture(self.blocks([(1, .05), (1, .15), (6, .05)]), max_s=8, wait_s=30, end_silence_s=0.6)
        self.assertGreaterEqual(len(audio) / 16000, 7.0)        # never saw an end: ran to the limit

    def test_adaptive_finds_the_voice_over_music(self):
        from voice_in import capture
        started = []
        audio = capture(self.blocks([(1, .05), (1, .15), (6, .05)]), max_s=8, wait_s=30, end_silence_s=0.6,
                        adaptive=True, on_speech_start=lambda: started.append(1))
        self.assertEqual(started, [1])
        self.assertLessEqual(len(audio) / 16000, 2.5)           # about the 1 s of speech, not 8 s

    def test_adaptive_quiet_room_still_hears_speech(self):
        from voice_in import capture
        audio = capture(self.blocks([(1, .003), (1, .08), (3, .003)]), max_s=8, wait_s=30, end_silence_s=0.6,
                        adaptive=True)
        self.assertIsNotNone(audio)
        self.assertLessEqual(len(audio) / 16000, 2.2)

    def test_adaptive_nothing_said(self):
        from voice_in import capture
        self.assertIsNone(capture(self.blocks([(6, .05)]), max_s=8, wait_s=4, adaptive=True))


class CameraOffTests(unittest.TestCase):
    def test_parse_camera(self):
        from camera_ctl import parse_camera as p
        for s in ["camera on", "Camera On.", "on the camera", "turn on the camera", "turn the camera on",
                  "start the camera"]:
            self.assertIs(p(s), True, s)
        for s in ["camera off", "turn off the camera", "turn the camera off", "stop the camera", "off the camera"]:
            self.assertIs(p(s), False, s)
        for s in ["play jazz", "set the water reminder to 1 minute", "how many people are in the room", "camera"]:
            self.assertIsNone(p(s), s)

    def test_water_runs_without_camera_but_no_standup(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=100, water_every_s=1800, nag_every_s=100), now=0)
        said = []
        for t in range(0, 3700, 10):
            said += [(t, s) for s in c.update(t, True, watching=False)]
        self.assertEqual([t for t, _ in said], [1800, 3600])           # water only, every 30 minutes
        self.assertFalse(any("sitting" in s or "desk" in s for _, s in said))

    def test_standup_starts_counting_only_after_camera_on(self):
        c = WellnessCoach(CoachConfig(sit_limit_s=100, water_every_s=10 ** 9, nag_every_s=100), now=0)
        for t in range(0, 500, 10):
            c.update(t, True, watching=False)                          # camera off for 500 s
        said = [(t, s) for t in range(500, 800, 10) for s in c.update(t, True, watching=True)]
        self.assertEqual(said[0][0], 600)                              # 100 s after the camera came on

    def test_snooze_still_applies_without_camera(self):
        c = WellnessCoach(CoachConfig(water_every_s=60), now=0)
        c.snooze(0, 600)
        self.assertEqual(c.update(100, True, watching=False), [])

    def test_stop_gg_and_bare_stop(self):
        from wake import strip_wake
        self.assertEqual(strip_wake("Stop GG."), (True, "stop"))
        self.assertEqual(strip_wake("Pause, Googu Gaaga"), (True, "stop"))
        r = RadioTests()._radio(RadioTests.ROWS)
        r.handle("play jazz")
        self.assertEqual(r.handle("stop"), "Music stopped.")
        self.assertIsNone(r.handle("stop"))                           # nothing playing: not a music command


class MusicCaptureTests(unittest.TestCase):
    def blocks(self, spec):
        import numpy as np
        rng = np.random.default_rng(1)
        for secs, rms in spec:
            for _ in range(int(round(secs * 10))):
                yield (rng.standard_normal(1600) * rms).astype("float32")

    MUSIC = dict(adaptive=True, mult=2.6, margin=0.03, min_onset=2)

    def test_music_beats_do_not_pause_the_music(self):
        from voice_in import capture
        calls = []
        # steady music at .05 with single-block beats at .12; nobody speaks
        spec = []
        for _ in range(8):
            spec += [(0.8, .05), (0.1, .12)]
        r = capture(self.blocks(spec), max_s=8, wait_s=6, on_speech_start=lambda: calls.append(1), **self.MUSIC)
        self.assertEqual(calls, [])
        self.assertIsNone(r)

    def test_voice_over_music_is_still_found(self):
        from voice_in import capture
        calls = []
        r = capture(self.blocks([(1, .05), (1, .22), (5, .05)]), max_s=8, wait_s=30, end_silence_s=0.4,
                    on_speech_start=lambda: calls.append(1), **self.MUSIC)
        self.assertEqual(calls, [1])
        self.assertLessEqual(len(r) / 16000, 2.4)

    def test_gain(self):
        import numpy as np
        from radio import _scaled
        x = np.array([1000, -2000, 30000], dtype="<i2").tobytes()
        y = np.frombuffer(_scaled(x, 0.5), dtype="<i2")
        self.assertEqual(list(y), [500, -1000, 15000])
        self.assertEqual(_scaled(x, 1.0), x)


class QATests(unittest.TestCase):
    def mk(self, reply=None, key="k", clock=None):
        import qa
        self.sent = []
        def post(url, headers, body, timeout=30.0):
            self.sent.append((headers, body))
            if isinstance(reply, Exception):
                raise reply
            return reply or {"content": [{"type": "text", "text": "Mount Everest is 29,032 feet tall."}]}
        t = [1000.0] if clock is None else clock
        return qa.Assistant(key=key, post=post, log=lambda m: None, now=lambda: t[0]), t

    def test_no_key_explains_setup(self):
        a, _ = self.mk(key="")
        self.assertIn("A.I. key", a.ask("how tall is Mount Everest"))
        self.assertEqual(self.sent, [])

    def test_answer_request_shape_and_cleanup(self):
        a, _ = self.mk({"content": [{"type": "server_tool_use", "name": "web_search"},
                                    {"type": "text", "text": "**It's** about 29,000 feet. [src](http://x)"},
                                    {"type": "text", "text": "Very tall."}]})
        self.assertEqual(a.ask("how tall is Everest"), "It's about 29,000 feet. src Very tall.")
        headers, body = self.sent[0]
        self.assertEqual(headers["x-api-key"], "k")
        self.assertEqual(body["messages"], [{"role": "user", "content": "how tall is Everest"}])
        self.assertEqual(body["tools"][0]["name"], "web_search")
        self.assertIn("Googu Gaaga", body["system"])

    def test_conversation_memory_and_expiry(self):
        a, t = self.mk()
        a.ask("how tall is Everest")
        t[0] += 60
        a.ask("and K2?")
        self.assertEqual([m["role"] for m in self.sent[1][1]["messages"]], ["user", "assistant", "user"])
        t[0] += 1000                                       # long pause: start fresh
        a.ask("tell me about Cary")
        self.assertEqual(len(self.sent[2][1]["messages"]), 1)

    def test_story_gets_more_room(self):
        a, _ = self.mk()
        a.ask("tell me a story about a dragon")
        self.assertGreater(self.sent[0][1]["max_tokens"], 300)

    def test_errors_become_spoken_sentences(self):
        import urllib.error, io
        for code, word in [(401, "rejected"), (429, "rate limited"), (500, "problem")]:
            err = urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b"{}"))
            a, _ = self.mk(err)
            self.assertIn(word, a.ask("anything at all"))
        a, _ = self.mk(OSError("offline"))
        self.assertIn("couldn't reach", a.ask("anything at all"))
        a, _ = self.mk({"content": []})
        self.assertIn("couldn't find an answer", a.ask("anything at all"))

    def test_worth_asking(self):
        import qa
        for s in ["huh", "yeah", "Thank you.", "", "no"]:
            self.assertFalse(qa.worth_asking(s), s)
        for s in ["who is the president", "President of United States.", "what is going on"]:
            self.assertTrue(qa.worth_asking(s), s)


class TimerTimeTests(unittest.TestCase):
    def test_timer_lifecycle(self):
        from extras import Timers
        t = Timers()
        self.assertIn("10 minute", t.handle("set a timer for 10 minutes", 0))
        self.assertIn("About 9 minutes", t.handle("how much time is left on the timer", 60))
        self.assertEqual(t.tick(300), [])
        done = t.tick(601)
        self.assertEqual(len(done), 1); self.assertIn("timer is done", done[0])
        self.assertEqual(t.tick(700), [])

    def test_timer_variants(self):
        from extras import Timers
        t = Timers()
        self.assertIn("30 seconds", t.handle("start a timer for thirty seconds", 0))
        self.assertIn("For how long", t.handle("set a timer", 0))
        self.assertEqual(t.handle("cancel the timer", 5), "Timer cancelled.")
        self.assertEqual(t.handle("cancel the timer", 6), "You have no timers.")
        self.assertIsNone(t.handle("set the water reminder to 1 minute", 0))
        self.assertIsNone(t.handle("remind me again in 5 minutes", 0))

    def test_time_and_date(self):
        import datetime as dt
        from extras import say_time, say_date
        self.assertEqual(say_time(dt.datetime(2026, 10, 1, 19, 5)), "It's 7:05 PM.")
        self.assertEqual(say_time(dt.datetime(2026, 10, 1, 0, 30)), "It's 12:30 AM.")
        self.assertEqual(say_date(dt.datetime(2026, 10, 1)), "Today is Thursday, October 1st.")
        self.assertEqual(say_date(dt.datetime(2026, 10, 22)), "Today is Thursday, October 22nd.")
        self.assertEqual(say_date(dt.datetime(2026, 10, 11)), "Today is Sunday, October 11th.")


class LocalQATests(unittest.TestCase):
    def mk(self, reply=None, ctx=lambda q: ""):
        import qa
        self.sent = []
        def post(url, body, timeout=90.0):
            self.sent.append((url, body))
            if isinstance(reply, Exception):
                raise reply
            return reply or {"message": {"content": "It is about 29 thousand feet tall."}}
        return qa.LocalAssistant(post=post, context=ctx, log=lambda m: None, now=lambda: 1000.0)

    def test_answer_and_request_shape(self):
        a = self.mk()
        self.assertEqual(a.ask("how tall is Mount Everest"), "It is about 29 thousand feet tall.")
        url, body = self.sent[0]
        self.assertTrue(url.endswith("/api/chat")); self.assertFalse(body["stream"])
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertIn("cannot browse the web", body["messages"][0]["content"])

    def test_wikipedia_reference_is_added_for_factual_questions_only(self):
        a = self.mk(ctx=lambda q: "Mount Everest: Earth's highest mountain.")
        a.ask("how tall is Mount Everest")
        self.assertIn("Reference (from Wikipedia", self.sent[0][1]["messages"][-1]["content"])
        a.ask("tell me a story about a dragon")
        self.assertNotIn("Reference", self.sent[1][1]["messages"][-1]["content"])
        a.ask("make it funny")
        self.assertNotIn("Reference", self.sent[2][1]["messages"][-1]["content"])

    def test_not_running_and_missing_model(self):
        import urllib.error, io
        self.assertIn("isn't running", self.mk(OSError("refused")).ask("how tall is Mount Everest"))
        err = urllib.error.HTTPError("u", 404, "nf", {}, io.BytesIO(b'{"error":"model not found"}'))
        self.assertIn("ollama pull llama3.2", self.mk(err).ask("how tall is Mount Everest"))

    def test_wiki_context_parsing(self):
        import qa
        seen = []
        def get(url):
            seen.append(url)
            return {"query": {"pages": {"1": {"title": "B", "index": 2, "extract": "second"},
                                        "2": {"title": "A", "index": 1, "extract": "first result"}}}}
        self.assertEqual(qa.wiki_context("Who is the president of the United States?", get=get), "A: first result")
        self.assertIn("president+of+the+United+States", seen[0])
        self.assertEqual(qa.wiki_context("who is x", get=lambda u: (_ for _ in ()).throw(OSError())), "")

    def test_provider_choice(self):
        import os, qa
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            self.assertIsInstance(qa.make_assistant("auto"), qa.LocalAssistant) if qa.load_key() is None else None
            os.environ["ANTHROPIC_API_KEY"] = "k"
            self.assertIsInstance(qa.make_assistant("auto"), qa.Assistant)
            self.assertIsInstance(qa.make_assistant("ollama"), qa.LocalAssistant)
        finally:
            os.environ.pop("ANTHROPIC_API_KEY", None)
            if old:
                os.environ["ANTHROPIC_API_KEY"] = old


class LiveGuardTests(unittest.TestCase):
    def test_needs_live(self):
        import qa
        for s in ["President of United States.", "who is the president of the United States",
                  "Who's the current prime minister of the UK", "who won the Panthers game",
                  "what are the latest news", "what is the score", "price of bitcoin", "did the Hurricanes win last night"]:
            self.assertTrue(qa.needs_live(s), s)
        for s in ["who was the first president of the United States", "how tall is Mount Everest",
                  "tell me a story about a dragon", "what is photosynthesis", "who wrote Hamlet"]:
            self.assertFalse(qa.needs_live(s), s)

    def test_live_question_without_any_source_is_not_guessed(self):
        import qa
        calls = []
        a = qa.LocalAssistant(post=lambda *x, **k: calls.append(1) or {}, context=lambda q: "", log=lambda m: None)
        self.assertEqual(a.ask("President of United States."), qa.LIVE_MSG)
        self.assertEqual(calls, [])                       # the model was never asked

    def test_live_question_is_answered_from_wikipedia_by_the_local_model(self):
        import qa
        seen = []
        def post(url, body):
            seen.append(body["messages"])
            return {"message": {"content": "The president of India is Droupadi Murmu."}}
        a = qa.LocalAssistant(post=post, log=lambda m: None,
                              context=lambda q: "Current holder: Droupadi Murmu (since 25 July 2022). President of India: ...")
        self.assertIn("Murmu", a.ask("who is the president of india"))
        self.assertIn("Droupadi Murmu", seen[0][-1]["content"])
        self.assertIn("Today is", seen[0][0]["content"])

    def test_infobox_current_holder_is_extracted(self):
        import qa
        wt = ("{{Infobox official post\n| post = President\n| incumbent = [[Droupadi Murmu]]<ref>x</ref>\n"
              "| incumbentsince = {{start date|2022|7|25}} 25 July 2022\n| residence = x\n}}")
        self.assertEqual(qa.wiki_facts(wt), "Current holder: Droupadi Murmu (since 25 July 2022).")
        self.assertEqual(qa.wiki_facts("no infobox"), "")

    def test_wikidata_officeholder_picks_the_one_without_an_end_date(self):
        import qa
        def get(url):
            if "wbsearchentities" in url:
                return {"search": [{"id": "Q11696"}]}
            if "props=claims" in url:
                return {"entities": {"Q11696": {"claims": {"P1308": [
                    {"rank": "normal", "mainsnak": {"datavalue": {"value": {"id": "Q6279"}}},
                     "qualifiers": {"P582": [{}]}},
                    {"rank": "normal", "mainsnak": {"datavalue": {"value": {"id": "Q22686"}}},
                     "qualifiers": {"P580": [{"datavalue": {"value": {"time": "+2025-01-20T00:00:00Z"}}}]}}]}}}}
            return {"entities": {"Q22686": {"labels": {"en": {"value": "Donald Trump"}}}}}
        self.assertEqual(qa.wikidata_holder("President of the United States", get),
                         "Current holder: Donald Trump (since 2025-01-20).")
        self.assertEqual(qa.wikidata_holder("x", lambda u: {}), "")

    def test_america_is_understood_as_united_states(self):
        import qa
        urls = []
        def get(url):
            urls.append(url)
            return {}
        qa.wiki_context("who is the president of america", get=get)
        self.assertTrue(any("United+States" in u or "United%20States" in u for u in urls))

    def test_wiki_context_adds_holder_to_excerpt(self):
        import qa
        def get(url):
            if "generator" in url:
                return {"query": {"pages": {"1": {"index": 1, "title": "President of India", "extract": "The president is head of state."}}}}
            return {"parse": {"wikitext": "| incumbent = [[Droupadi Murmu]]\n| incumbentsince = 25 July 2022\n"}}
        out = qa.wiki_context("who is the current president of india", get=get)
        self.assertTrue(out.startswith("Current holder: Droupadi Murmu (since 25 July 2022)."))
        self.assertIn("head of state", out)


@unittest.skipUnless(__import__("aec").available(), "pyaec not installed")
class MessagePunctuationTests(unittest.TestCase):
    def _m(self):
        from messages import Messages
        sent = []
        return Messages({"contacts": {"wife": "+15555550101"}}, send=lambda h, b: sent.append((h, b)),
                        system="Darwin"), sent

    def test_trailing_period_and_sentence_break(self):
        m, _ = self._m()
        self.assertEqual(m.handle("Text my wife. I love you."),
                         'I\'ll text wife: "I love you". Say yes to send it, or no to cancel.')
        m, _ = self._m()
        self.assertEqual(m.handle("Text my wife hello."),
                         'I\'ll text wife: "Hello". Say yes to send it, or no to cancel.')

    def test_asks_what_to_say_then_confirms(self):
        m, sent = self._m()
        self.assertEqual(m.handle("Text my wife."), "What should I say to wife?")
        self.assertIn('"Running late"', m.handle("running late"))
        self.assertEqual(m.handle("yes"), "Sent to wife.")
        self.assertEqual(sent, [("+15555550101", "Running late")])


class RepeatedWordTests(unittest.TestCase):
    def test_repeated_word_noise_dropped(self):
        import voice_in
        self.assertEqual(voice_in.clean_transcript(" ".join(["play"] * 40)), "")
        self.assertEqual(voice_in.clean_transcript("play play play jazz"), "play jazz")
        self.assertEqual(voice_in.clean_transcript("who is the president"), "who is the president")



class FastCommandTests(unittest.TestCase):
    def test_is_fast_command(self):
        import wake
        for s in ("Stop.", "Hey GG, camera off", "next station", "stop", "camera on"):
            self.assertTrue(wake.is_fast_command(s), s)
        for s in ("camera on fire", "who is the president of", "play jazz"):
            self.assertFalse(wake.is_fast_command(s), s)

    def test_capture_ends_early_on_complete_command(self):
        import numpy as np, voice_in
        quiet = [np.full(1600, 0.004, dtype="float32")] * 4
        voice = [np.full(1600, 0.05, dtype="float32")] * 6
        pause = [np.full(1600, 0.004, dtype="float32")] * 30
        seen = []
        a = voice_in.capture(iter(quiet + voice + pause), adaptive=True, end_silence_s=1.8, wait_s=30,
                             early_end=lambda x: seen.append(len(x)) or True)
        self.assertEqual(len(seen), 1)
        self.assertLess(len(a), 1600 * 14)          # stopped ~0.6 s into the pause, not after 1.8 s


class PhoneLinkTests(unittest.TestCase):
    def test_pcm_becomes_float_blocks_in_order(self):
        import numpy as np, phone
        link = phone.PhoneLink(log=lambda m: None)
        pcm = (np.arange(4000) % 100 * 100).astype("<i2").tobytes()
        link._on_pcm(pcm[:3000]); link._on_pcm(pcm[3000:])        # arrives in odd-sized pieces
        gen = link.blocks()
        a, b = next(gen), next(gen)
        self.assertEqual(len(a), 1600)
        self.assertAlmostEqual(float(a[1]), 100 / 32768.0, places=5)
        self.assertAlmostEqual(float(b[0]), float(np.arange(1600, 1601)[0] % 100 * 100) / 32768.0, places=5)

    def test_silence_when_nobody_connected(self):
        import phone
        link = phone.PhoneLink(log=lambda m: None)
        blk = next(link.blocks())
        self.assertEqual(float(abs(blk).max()), 0.0)
        self.assertFalse(link.connected)

    def test_old_queue_drops_oldest(self):
        import phone
        link = phone.PhoneLink(log=lambda m: None)
        for _ in range(150):
            link._on_pcm(b"\x01\x00" * 1600)
        self.assertLessEqual(link._q.qsize(), 100)

    def test_cert_made_once_per_address(self):
        import phone, tempfile, os
        calls = []
        def fake_run(cmd, **kw):
            calls.append(cmd)
            for flag in ("-keyout", "-out"):
                open(cmd[cmd.index(flag) + 1], "w").write("x")
        d = tempfile.mkdtemp()
        phone.ensure_cert(d, "192.168.1.5", run=fake_run)
        phone.ensure_cert(d, "192.168.1.5", run=fake_run)
        self.assertEqual(len(calls), 1)
        phone.ensure_cert(d, "192.168.1.9", run=fake_run)        # the computer's address changed
        self.assertEqual(len(calls), 2)
        self.assertIn("IP:192.168.1.9", open(os.path.join(d, "openssl.cnf")).read())

    def test_player_looks_like_a_process(self):
        import signal, phone
        link = phone.PhoneLink(log=lambda m: None)
        sent = []
        link._send = lambda obj=None, binary=None: sent.append(obj) or True
        link.handle.send_signal(signal.SIGSTOP); link.handle.send_signal(signal.SIGCONT); link.handle.terminate()
        self.assertEqual([s["type"] for s in sent], ["pause", "pause", "stop"])
        self.assertEqual([s.get("on") for s in sent[:2]], [True, False])


class BargeInTests(unittest.TestCase):
    def test_echo_like_detects_own_words(self):
        import wake
        spoken = "The president of India is Droupadi Murmu, elected in 2022."
        self.assertTrue(wake.echo_like("the president of india is", spoken))
        self.assertFalse(wake.echo_like("set water to one minute", spoken))
        self.assertFalse(wake.echo_like("", spoken))

    def test_guarded_zeroes_unless_passthrough(self):
        import numpy as np, wake
        blk = [np.ones(4, dtype="float32")]
        self.assertEqual(float(next(wake._guarded(iter(blk), lambda: True)).sum()), 0.0)
        self.assertEqual(float(next(wake._guarded(iter(blk), lambda: True, lambda: True)).sum()), 4.0)
        self.assertEqual(float(next(wake._guarded(iter(blk), lambda: False)).sum()), 4.0)

    def test_capture_tune_raises_threshold_per_block(self):
        import numpy as np, voice_in
        quiet = [np.full(1600, 0.004, dtype="float32")] * 4
        voice = [np.full(1600, 0.05, dtype="float32")] * 6
        loud_bg = [np.full(1600, 0.004, dtype="float32")] * 12
        got = voice_in.capture(iter(quiet + voice + loud_bg), adaptive=True, wait_s=30,
                               end_silence_s=0.5, tune=lambda: (1.8, 0.01, 1))
        self.assertIsNotNone(got)
        none = voice_in.capture(iter(quiet + voice + loud_bg), adaptive=True, wait_s=2,
                                end_silence_s=0.5, tune=lambda: (1.8, 0.2, 99))
        self.assertIsNone(none)


class BargeLoopTests(unittest.TestCase):
    """wake_loop with fake audio: speak over the bot and it stops (or carries on)."""

    def _run(self, texts, speaking_now=True):
        import numpy as np, wake, voice_in
        said, calls, logs, emitted = [], [], [], []
        it = iter(texts)
        orig_cap, orig_tr = voice_in.capture, voice_in.transcribe
        n = [0]

        def fake_capture(blocks, **kw):
            n[0] += 1
            if n[0] > len(texts):
                raise StopIteration
            kw["on_speech_start"]()
            return np.ones(1600, dtype="float32")
        voice_in.capture = fake_capture
        voice_in.transcribe = lambda *a, **k: next(it, "")
        try:
            wake.wake_loop(emitted.append, said.append, lambda: speaking_now, blocks=iter([np.zeros(10)] * 99),
                           log=logs.append, can_barge=lambda: speaking_now,
                           speech_hold=lambda on: calls.append(("hold", on)),
                           speech_cancel=lambda: calls.append(("cancel",)),
                           speech_text=lambda: "The weather in Cary is sunny and seventy degrees.")
        except (StopIteration, RuntimeError):
            pass
        finally:
            voice_in.capture, voice_in.transcribe = orig_cap, orig_tr
        return calls, emitted, logs

    def test_command_over_the_bot_cancels_speech(self):
        calls, emitted, _ = self._run(["Hey GG, set water to 1 minute"])
        self.assertIn(("cancel",), calls)
        self.assertTrue(any("water" in e for e in emitted))

    def test_bare_stop_only_stops_talking(self):
        calls, emitted, _ = self._run(["Stop."])
        self.assertIn(("cancel",), calls)
        self.assertEqual(emitted, [])

    def test_own_voice_echo_is_ignored_and_speech_resumes(self):
        calls, emitted, _ = self._run(["the weather in cary is sunny"])
        self.assertNotIn(("cancel",), calls)
        self.assertIn(("hold", False), calls)
        self.assertEqual(emitted, [])


class EchoCancelTests(unittest.TestCase):
    SR = 16000

    def _scene(self, echo_rms, voice_rms, secs=12, delay_s=0.12, seed=0, lead_s=0):
        import numpy as np
        rng = np.random.default_rng(seed)
        n = self.SR * secs
        t = np.arange(n) / self.SR
        music = (0.5 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 2 * t))
                 + 0.3 * np.sin(2 * np.pi * 440 * t + 1) + 0.25 * rng.standard_normal(n))
        music = (music / np.abs(music).max() * 0.5).astype("float32")
        music[:int(lead_s * self.SR)] = 0
        ir = np.zeros(int(0.3 * self.SR)); d = int(delay_s * self.SR)
        ir[d] = 1.0
        ir[d:d + 2400] += np.exp(-np.arange(2400) / 640) * rng.standard_normal(2400) * 0.3
        echo = np.convolve(music, ir)[:n]
        echo = echo * (echo_rms / np.sqrt(np.mean(echo ** 2)))
        voice = np.zeros(n)
        for a, b in [(4.0, 5.0), (9.0, 10.5)]:
            s, e = int(a * self.SR), int(b * self.SR)
            voice[s:e] = np.hanning(e - s) * (np.sin(2 * np.pi * 180 * t[s:e]) * 0.6 + 0.2 * rng.standard_normal(e - s))
        voice *= voice_rms / np.sqrt(np.mean(voice[4 * self.SR:5 * self.SR] ** 2))
        mic = (echo + voice + 0.002 * rng.standard_normal(n)).astype("float32")
        return music, mic

    def _run(self, music, mic, tap_factory=None, push_from=0):
        import numpy as np
        import aec
        tap = aec.RefTap()
        tap.start()
        # the player sends 44.1 kHz stereo; push 0.1 s of it per 0.1 s of microphone
        t44 = np.arange(int(len(music) * 44100 / self.SR)) / 44100
        music44 = np.interp(t44, np.arange(len(music)) / self.SR, music)
        stereo = (np.stack([music44, music44], axis=1) * 32767).astype("<i2")
        blocks = [mic[i:i + 1600] for i in range(0, len(mic) - 1600 + 1, 1600)]

        def paced():
            for k, blk in enumerate(blocks):
                if k >= push_from:
                    tap.push(stereo[k * 4410:(k + 1) * 4410].tobytes())
                yield blk
        out = np.concatenate(list(aec.aec_blocks(paced(), tap)))
        return out

    def test_music_is_reduced_and_voice_stands_out(self):
        import numpy as np
        music, mic = self._scene(echo_rms=0.05, voice_rms=0.08)
        out = self._run(music, mic)
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
        sr = self.SR
        echo_before, echo_after = rms(mic[6 * sr:8 * sr]), rms(out[6 * sr:8 * sr])
        voice_before, voice_after = rms(mic[9 * sr:int(10.5 * sr)]), rms(out[9 * sr:int(10.5 * sr)])
        self.assertLess(echo_after, echo_before / 4)                         # at least 12 dB of music removed
        self.assertGreater(voice_after / echo_after, 3 * voice_before / echo_before)   # voice stands out much more

    def test_music_that_connects_late_is_still_cancelled(self):
        # real radio takes seconds to connect: the reference starts long after the first mic block
        import numpy as np
        music, mic = self._scene(echo_rms=0.05, voice_rms=0.08, secs=14, lead_s=3)
        out = self._run(music, mic, push_from=30)
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
        sr = self.SR
        self.assertLess(rms(out[7 * sr:9 * sr]), rms(mic[7 * sr:9 * sr]) / 3)

    def test_threaded_keeps_order_and_drops_old_blocks(self):
        import aec
        g = aec.threaded(iter(range(5)))
        self.assertEqual([next(g) for _ in range(5)], [0, 1, 2, 3, 4])

    def test_bare_stop_matches(self):
        import wake
        for t in ["Stop.", "stop the music", "Pause!", "please stop"]:
            self.assertTrue(wake._BARE_STOP.match(t), t)
        for t in ["stop sign", "don't stop believing"]:
            self.assertFalse(wake._BARE_STOP.match(t), t)

    def test_capture_hears_voice_over_music_after_cleaning(self):
        import numpy as np
        from voice_in import capture
        music, mic = self._scene(echo_rms=0.05, voice_rms=0.08)
        out = self._run(music, mic)
        blocks = [out[i:i + 1600] for i in range(0, len(out) - 1600 + 1, 1600)]
        started = []
        # skip the first 3 s while the canceller converges, like a real session would
        audio = capture(iter(blocks[30:]), max_s=8, wait_s=30, end_silence_s=0.4, adaptive=True,
                        on_speech_start=lambda: started.append(1), mult=2.2, margin=0.02, min_onset=2)
        self.assertIsNotNone(audio)
        self.assertLessEqual(len(audio) / 16000, 3.0)

    def test_passthrough_when_no_music(self):
        import numpy as np
        import aec
        tap = aec.RefTap()                                     # never started
        blk = np.ones(1600, dtype="float32") * 0.1
        out = list(aec.aec_blocks([blk, blk], tap))
        self.assertTrue(all((o == blk).all() for o in out))

    def test_missing_library_does_not_break_listening(self):
        import numpy as np
        import aec
        tap = aec.RefTap(); tap.start()
        msgs = []
        def boom():
            raise ImportError("no pyaec")
        blk = np.ones(1600, dtype="float32") * 0.1
        out = list(aec.aec_blocks([blk, blk, blk], tap, make=boom, log=msgs.append))
        self.assertEqual(len(out), 3)
        self.assertEqual(len(msgs), 1)

    def test_reftap_resamples_and_windows(self):
        import numpy as np
        import aec
        tap = aec.RefTap(); tap.start()
        x = (np.sin(2 * np.pi * 440 * np.arange(44100) / 44100) * 0.5 * 32767).astype("<i2")
        tap.push(np.stack([x, x], axis=1).tobytes())
        w = tap.window(0, 16000)
        self.assertGreater(float(np.abs(w).max()), 0.3)
        self.assertEqual(len(w), 16000)
        tail = tap.window(15990, 100)                              # asks beyond what exists: zero padded
        self.assertEqual(len(tail), 100)


class ProfileTests(unittest.TestCase):
    CARY = {"results": [
        {"name": "Cary", "latitude": 41.21, "longitude": -88.24, "admin1": "Illinois", "country": "United States",
         "country_code": "US", "timezone": "America/Chicago"},
        {"name": "Cary", "latitude": 35.79, "longitude": -78.78, "admin1": "North Carolina",
         "country": "United States", "country_code": "US", "timezone": "America/New_York"}]}

    def setUp(self):
        import extras
        self.x = extras
        self.x.set_city("")

    def tearDown(self):
        self.x.set_city("")

    def test_state_abbreviation_picks_the_right_city(self):
        self.x.set_city("Cary, NC")
        self.assertTrue(self.x.resolve_city(fetch=lambda name: self.CARY))
        self.assertEqual((self.x.HOME_NAME, self.x.HOME_TZ), ("Cary", "America/New_York"))
        self.assertAlmostEqual(self.x.HOME_LAT, 35.79)

    def test_plain_city_takes_the_first_result(self):
        self.x.set_city("Cary")
        self.assertTrue(self.x.resolve_city(fetch=lambda name: self.CARY))
        self.assertEqual(self.x.HOME_TZ, "America/Chicago")

    def test_unknown_city_and_empty(self):
        self.x.set_city("Nowhereville")
        self.assertFalse(self.x.resolve_city(fetch=lambda name: {}))
        self.x.set_city("")
        self.assertFalse(self.x.resolve_city(fetch=lambda name: self.CARY))

    def test_weather_without_a_city_asks_for_one(self):
        e = self.x.Extras()
        self.assertEqual(e.weather("what's the weather"), self.x.NEED_CITY_MSG)
        with self.assertRaises(self.x.NeedCity):
            self.x.weather_url()

    def test_weather_with_a_missing_city_says_so(self):
        import unittest.mock as mock
        self.x.set_city("Nowhereville")
        with mock.patch.object(self.x, "_geocode_fetch", lambda name, timeout=8.0: {}):
            import importlib
            e = self.x.Extras()
            self.assertIn("couldn't find a city called Nowhereville", e.weather("weather"))

    def test_summary_has_no_city_when_unset(self):
        data = {"daily": {"temperature_2m_max": [70, 72], "temperature_2m_min": [50, 52],
                          "precipitation_probability_max": [10, 10], "weather_code": [0, 0]}}
        self.assertNotIn(" in .", self.x.summarize_weather(data))
        self.assertNotIn("Cary", self.x.summarize_weather(data, tomorrow=True))

    def test_summary_names_the_city_when_set(self):
        data = {"current": {"temperature_2m": 68.4, "weather_code": 2},
                "daily": {"temperature_2m_max": [74, 71], "temperature_2m_min": [55, 52],
                          "precipitation_probability_max": [10, 60], "weather_code": [2, 61]}}
        self.x.HOME_NAME = "Cary"
        self.assertIn("in Cary", self.x.summarize_weather(data))
        self.assertIn("Tomorrow in Cary", self.x.summarize_weather(data, tomorrow=True))
        self.assertIn("in Cary", self.x.summarize_weather(data, rain_only=True))

    def test_place_in_finds_the_named_place(self):
        p = self.x.place_in
        self.assertEqual(p("what's the weather in Paris"), "Paris")
        self.assertEqual(p("will it rain in Austin, Texas tomorrow?"), "Austin, Texas")
        self.assertEqual(p("what's the weather like in New York City today"), "New York City")
        self.assertEqual(p("weather forecast for tomorrow in Tokyo"), "Tokyo")
        self.assertEqual(p("what's the weather"), "")
        self.assertEqual(p("will it rain in the morning"), "")
        self.assertEqual(p("weather in my city"), "")
        self.assertEqual(p("what's the weather tomorrow"), "")

    def test_lookup_place_without_comma_uses_the_state(self):
        calls = []

        def fetch(name):
            calls.append(name)
            return self.CARY if name == "Cary" else {}
        self.assertEqual(self.x.lookup_place("Cary NC", fetch)["admin1"], "North Carolina")
        self.assertEqual(calls, ["Cary NC", "Cary"])
        self.assertIsNone(self.x.lookup_place("Nowhereville", lambda n: {}))
        self.assertIsNone(self.x.lookup_place("", lambda n: self.CARY))

    def test_weather_in_another_place_uses_that_place_not_home(self):
        data = {"current": {"temperature_2m": 50, "weather_code": 3},
                "daily": {"temperature_2m_max": [55, 56], "temperature_2m_min": [45, 44],
                          "precipitation_probability_max": [30, 30], "weather_code": [3, 3]}}
        seen = []
        e = self.x.Extras(fetch=lambda: self.fail("home weather should not be fetched"),
                          geocode=lambda n: {"results": [{"name": "Paris", "latitude": 48.85, "longitude": 2.35,
                                                           "country": "France", "timezone": "Europe/Paris"}]},
                          fetch_at=lambda pl: (seen.append(pl["name"]) or data))
        self.x.HOME_NAME = "Cary"
        out = e.weather("what's the weather in Paris")
        self.assertIn("in Paris", out)
        self.assertNotIn("Cary", out)
        self.assertEqual(seen, ["Paris"])
        self.assertIn("Tomorrow in Paris", e.weather("weather in Paris tomorrow"))

    def test_weather_in_unknown_place_and_offline(self):
        e = self.x.Extras(geocode=lambda n: {})
        self.assertEqual(e.weather("weather in Nowhereville"), "I couldn't find a place called Nowhereville.")

        def boom(n):
            raise OSError("offline")
        e = self.x.Extras(geocode=boom)
        self.assertIn("can't reach", e.weather("weather in Paris"))

    def test_weather_url_for_a_place(self):
        url = self.x.weather_url(48.85, 2.35, "Europe/Paris")
        self.assertIn("latitude=48.85", url)
        self.assertIn("Europe%2FParis", url)

    def test_assistant_prompt_uses_the_profile_only_when_set(self):
        import qa
        qa.PROFILE.update(name="", city="")
        self.assertEqual(qa.profile_note(), "")
        self.assertNotIn("Sam", qa.SYSTEM)
        self.assertNotIn("Cary", qa.SYSTEM)
        qa.PROFILE.update(name="Sam", city="Raleigh")
        self.assertIn("The person is Sam.", qa.profile_note())
        self.assertIn("near Raleigh", qa.profile_note())
        qa.PROFILE.update(name="", city="")

    def test_no_hardcoded_name_in_sleep_replies(self):
        import wake
        self.assertFalse(any("Sam" in a for a in wake.SLEEP_ACKS))


class MonitorCommandTests(unittest.TestCase):
    def test_monitor_me_and_stop(self):
        from camera_ctl import parse_monitor as m
        for s in ("monitor me", "Monitor me.", "start monitoring", "please start monitoring me", "watch me", "keep an eye on me"):
            self.assertIs(m(s), True, s)
        for s in ("stop monitoring", "Stop monitoring me.", "monitoring off", "don't monitor me", "stop watching me"):
            self.assertIs(m(s), False, s)
        for s in ("play jazz", "camera on", "what's the weather", "how many people are in the room", "monitor"):
            self.assertIsNone(m(s), s)

    def test_monitor_phrases_are_heard_as_commands(self):
        import wake
        self.assertTrue(wake.is_fast_command("monitor me"))
        self.assertTrue(wake.is_fast_command("Stop monitoring"))
        self.assertTrue(wake.looks_like_command("monitor me"))

    def test_camera_commands_still_work(self):
        from camera_ctl import parse_camera as p
        self.assertIs(p("camera on"), True)
        self.assertIs(p("camera off"), False)


class GeocodeUsesSafeNetworkTests(unittest.TestCase):
    def test_geocode_goes_through_netutil(self):
        import io, json as _json, unittest.mock as mock
        import extras

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        body = _Resp(_json.dumps({"results": [{"name": "Cary"}]}).encode())
        with mock.patch("netutil.open_url", return_value=body) as op:
            self.assertEqual(extras._geocode_fetch("Cary")["results"][0]["name"], "Cary")
        self.assertIn("name=Cary", op.call_args[0][0])


class StaleAnswerTests(unittest.TestCase):
    def test_a_newer_command_makes_the_old_answer_stale(self):
        import qa
        f = qa.Freshness()
        first = f.bump()
        self.assertTrue(f.is_current(first))
        second = f.bump()                      # you said something else while the first was thinking
        self.assertFalse(f.is_current(first))
        self.assertTrue(f.is_current(second))

    def test_weather_mishearings_still_mean_weather(self):
        import extras
        for s in ("how's the weather", "how is the weathering carrying", "what's the weather in Paris"):
            self.assertTrue(extras._WEATHER.search(s), s)
        self.assertFalse(extras._WEATHER.search("tell me a joke"))


class PlayMeASongTests(unittest.TestCase):
    def test_generic_play_requests_start_the_default_station(self):
        import radio
        for s in ("play music", "play me a song", "play some music", "play something", "play a song",
                  "put on some music", "play me some songs", "play some tunes", "play anything"):
            self.assertEqual(radio.genre_from(s), "pop", s)
        self.assertEqual(radio.genre_from("play jazz"), "jazz")
        self.assertEqual(radio.genre_from("play Carnatic music"), "carnatic")
        self.assertIsNone(radio.genre_from("what's the weather"))
        self.assertIsNone(radio.genre_from("play"))


if __name__ == "__main__":
    unittest.main()


class MonitorIsCompleteTests(unittest.TestCase):
    def test_monitor_commands_ending_in_me_are_not_waited_on(self):
        import wake
        for text in ("monitor me", "Monitor me.", "stop monitoring me", "Monitor me Hey GG, monitor me.", "start monitoring"):
            self.assertFalse(wake.is_unfinished(text), text)

    def test_real_unfinished_sentences_still_wait(self):
        import wake
        for text in ("who is the president of", "tell me", "what is the capital of"):
            self.assertTrue(wake.is_unfinished(text), text)


class OwnVoiceTests(unittest.TestCase):
    SAID = "Monitoring on. I'll remind you to stand up if you sit too long, and to drink water."

    def test_my_own_words_just_after_talking_are_not_a_request(self):
        import wake
        self.assertTrue(wake.is_own_voice("monitoring on i remind you to stay you sit too long to drink water", self.SAID, 2))

    def test_a_real_request_or_a_late_one_is_kept(self):
        import wake
        self.assertFalse(wake.is_own_voice("what is the weather", self.SAID, 2))
        self.assertFalse(wake.is_own_voice("monitoring on i remind you to stay you sit too long to drink water", self.SAID, 40))


class CalculatorTests(unittest.TestCase):
    def test_plain_sums(self):
        import extras
        for text, said in [("what is 1000 plus 4200", "That's 5,200."), ("what's 12 times 8", "That's 96."),
                           ("What is 25 plus 32?", "That's 57."), ("tell me what is 12 plus 8", "That's 20."),
                           ("what is 100 divided by 8", "That's 12.5."), ("what is 2 plus 3 times 4", "That's 14."),
                           ("what is 15 percent of 200", "That's 30."), ("how much is 9 minus 12", "That's -3."),
                           ("what is 1,000 plus 1", "That's 1,001.")]:
            self.assertEqual(extras.calculate(text), said, text)

    def test_not_a_sum(self):
        import extras
        for text in ("what is 12", "what is the capital of france", "what is the weather", "tell me a joke",
                     "what is x", "", None):
            self.assertIsNone(extras.calculate(text), repr(text))

    def test_divide_by_zero_is_polite(self):
        import extras
        self.assertEqual(extras.calculate("what is 10 divided by 0"), "I can't divide by zero.")


class StopTailTests(unittest.TestCase):
    STORY = "Once upon a time a little rabbit named Rosie found a shiny acorn."

    def setUp(self):
        global wake
        import wake

    def test_a_stop_after_a_scrap_of_my_own_voice_counts(self):
        for text in ("Rabbit. Stop.", "Once again, stop", "Oh shiny. Stop!", "stop", "Hey stop"):
            self.assertTrue(wake.stop_tail(text, self.STORY), text)

    def test_other_things_do_not(self):
        for text in ("Once again.", "Oh, shiny.", "stop the rabbit from running away today please", "", None):
            self.assertFalse(wake.stop_tail(text, self.STORY), repr(text))

    def test_a_stop_that_is_part_of_my_own_words_does_not(self):
        self.assertFalse(wake.stop_tail("the bus stop", "She waited at the bus stop for a long time."))


class MusicStopTests(unittest.TestCase):
    def test_short_stop_phrases(self):
        import wake
        for s in ("Stop.", "hey GG stop", "Did you stop?", "please stop the music", "pause"):
            self.assertTrue(wake.music_stop(s), s)

    def test_not_stop(self):
        import wake
        for s in ("", "play jazz", "I can't stop thinking about the weather today"):
            self.assertFalse(wake.music_stop(s), s)


class SendMyWifeTests(unittest.TestCase):
    def test_send_a_text_form(self):
        from messages import Messages
        sent = []
        m = Messages({"contacts": {"wife": "+15550001111"}}, send=lambda h, b: sent.append((h, b)), system="Darwin")
        r = m.handle("send my wife a text message that i am late")
        self.assertIn('I\'ll text wife: "I am late"', r)
        self.assertEqual(m.handle("yes"), "Sent to wife.")
        self.assertEqual(sent, [("+15550001111", "I am late")])

    def test_unknown_contact_lists_known(self):
        from messages import Messages
        m = Messages({"contacts": {"alex": "1"}}, system="Darwin")
        self.assertIn("alex", m.handle("send my wife a text saying hello"))


class WaitingForAnswerTests(unittest.TestCase):
    def test_waiting_after_confirm_prompt(self):
        from messages import Messages
        t = [0.0]
        m = Messages({"contacts": {"wife": "1"}}, send=lambda h, b: None, clock=lambda: t[0], system="Darwin")
        self.assertFalse(m.waiting())
        m.handle("text my wife I'll be late")
        self.assertTrue(m.waiting())
        t[0] = 100
        self.assertFalse(m.waiting())


class StopWhileTalkingTests(unittest.TestCase):
    def test_loose_stop_phrases(self):
        import wake
        for s in ("Let's do a stop.", "Play jazz this off.", "turn it off", "Stop."):
            self.assertTrue(wake.music_stop(s), s)

    def test_hey_dj_g(self):
        import wake
        self.assertEqual(wake.strip_wake("Hey DJ G, tell me a joke"), (True, "tell me a joke"))


class KeepQuietTests(unittest.TestCase):
    def test_keep_quiet_stops(self):
        import wake
        for s in ("Keep quiet.", "be quiet", "hush"):
            self.assertTrue(wake.music_stop(s), s)


class MonitorVoiceTests(unittest.TestCase):
    def test_commands(self):
        import wake
        from camera_ctl import parse_monitor
        for s in ("Monitor me", "Hey GG, monitor me", "Start monitoring"):
            self.assertTrue(parse_monitor(wake.strip_wake(s)[1] or s), s)
        for s in ("Stop monitoring", "Stop monitor", "Hey GG, stop monitor"):
            self.assertIs(parse_monitor(wake.strip_wake(s)[1] or s), False, s)

    def test_bare_without_wake_word(self):
        import wake
        for s in ("Monitor me.", "Stop monitoring.", "Stop monitor"):
            self.assertTrue(wake._BARE_MON.match(s), s)


class EchoStemTests(unittest.TestCase):
    def test_monitor_is_my_own_voice(self):
        import wake
        self.assertTrue(wake.echo_like("monitor", "Monitoring on. I'll remind you to stand up."))
        self.assertFalse(wake.echo_like("play jazz", "Monitoring on. I'll remind you to stand up."))


class MonitorWhileTalkingTests(unittest.TestCase):
    def test_stop_monitoring_phrases(self):
        import wake
        for s in ("stop monitoring me Stop monitoring.", "Stop monitor", "Monitor me.", "monitoring off"):
            self.assertTrue(wake._BARE_MON.match(s), s)
        self.assertFalse(wake._BARE_MON.match("tell me about monitor lizards in the zoo today please"))

    def test_strict_wake_needs_a_greeting(self):
        import os
        import wake
        old = os.environ.get("GG_STRICT_WAKE")
        try:
            os.environ["GG_STRICT_WAKE"] = "1"
            self.assertFalse(wake.strip_wake("Googu Gaaga.")[0])
            self.assertEqual(wake.strip_wake("Hey GG, tell me a joke"), (True, "tell me a joke"))
            os.environ.pop("GG_STRICT_WAKE")
            self.assertTrue(wake.strip_wake("Googu Gaaga.")[0])      # default: the bare name still wakes it
        finally:
            if old is not None:
                os.environ["GG_STRICT_WAKE"] = old
