<?php
defined('MOODLE_INTERNAL') || die();

require_once(__DIR__ . '/locallib.php');

/**
 * AI Trainer (Ava) — floating chat widget block.
 *
 * Injects the Ava chat widget on Moodle pages and mints a short-lived
 * HS256 JWT from the logged-in Moodle user. The JWT is read by the
 * backend (app/api/auth.py) which requires the claims: user_id, exp, iat.
 */
class block_ai_trainer extends block_base {

    public function init() {
        $this->title = get_string('pluginname', 'block_ai_trainer');
    }

    public function applicable_formats() {
        return ['all' => true];
    }

    public function instance_allow_multiple() {
        return false;
    }

    public function hide_header() {
        return true;
    }

    public function instance_can_be_docked() {
        return false;
    }

    public function has_config() {
        return true;
    }

    public function get_content() {
        global $USER, $CFG, $COURSE, $PAGE;

        if ($this->content !== null) {
            return $this->content;
        }

        $this->content = new stdClass();

        // Don't render for logged-out / guest sessions — no user to authenticate.
        if (!isloggedin() || isguestuser()) {
            $this->content->text = '';
            $this->content->footer = '';
            return $this->content;
        }

        // ── Placement gate ───────────────────────────────────────────────────
        // The block instance is pinned site-wide at install, so placement is
        // controlled HERE from the admin setting 'display_locations' (a CSV of
        // keys: dashboard / course / site / everywhere). On a page NOT selected,
        // render nothing → script.js never loads → no floating widget.
        $locations = get_config('block_ai_trainer', 'display_locations');
        // Unset on first upgrade → fall back to a sane default (dashboard+course).
        if ($locations === false || $locations === null || $locations === '') {
            $locations = 'dashboard,course';
        }
        $locations = array_filter(array_map('trim', explode(',', $locations)));

        if (!in_array('everywhere', $locations, true)) {
            $pagetype = $PAGE->pagetype ?? '';
            $pageurl  = ($PAGE->url) ? $PAGE->url->get_path() : '';

            // Halaman list / katalog course (/course/index.php, category, atau /my/courses.php)
            $is_course_list = (strpos($pagetype, 'course-index') === 0) ||
                              ($pagetype === 'my-courses') ||
                              (strpos($pageurl, '/course/index.php') !== false) ||
                              (strpos($pageurl, '/my/courses.php') !== false);

            // Halaman materi (/course/view.php) & test/kuis (/mod/...)
            $is_course_content = (strpos($pagetype, 'course-view') === 0) ||
                                 (strpos($pagetype, 'mod-') === 0) ||
                                 !empty($PAGE->cm);

            $show =
                (in_array('dashboard', $locations, true) && $pagetype === 'my-index') ||
                (in_array('site', $locations, true)      && $pagetype === 'site-index') ||
                (in_array('course', $locations, true)    && $is_course_list && !$is_course_content);

            if (!$show) {
                $this->content->text = '';
                $this->content->footer = '';
                return $this->content;
            }
        }

        // ── Cohort Gate (SQL Direct Version - Zero Risk for Live Site) ───────
        if (!block_ai_trainer_user_allowed_by_cohort((int)$USER->id)) {
            return $this->content;
        }

        // Read admin-configured values, falling back to sane dev defaults.
        $BASE_URL = get_config('block_ai_trainer', 'backend_url');
        if (empty($BASE_URL)) {
            $BASE_URL = 'https://ai-trainer.lifeatamartha.com';
        }
        $BASE_URL = rtrim($BASE_URL, '/');

        // Cache-buster for static assets. Without a ?v= param browsers (and the
        // Moodle page cache) keep serving the OLD script.js/style.css after a
        // plugin upgrade, so UI changes never appear. Tie it to the installed
        // plugin version so every upgrade auto-busts; fall back to time() if the
        // version can't be read.
        $asset_ver = get_config('block_ai_trainer', 'version');
        if (empty($asset_ver)) {
            $asset_ver = time();
        }

        // ── Attention nudge config → JS globals. get_config() returns false
        // when a setting has never been saved, so distinguish "unset" from "0".
        $cfg_or = function ($name, $default) {
            $v = get_config('block_ai_trainer', $name);
            return ($v === false || $v === null || $v === '') ? $default : $v;
        };
        $nudge_enabled   = (int)$cfg_or('nudge_enabled', 1) ? 'true' : 'false';
        $nudge_text      = addslashes($cfg_or('nudge_text', 'Ask AI Trainer'));
        $nudge_interval_ms = max(5, (int)$cfg_or('nudge_interval', 45)) * 1000;  // floor 5s
        $nudge_visible_ms  = max(1, (int)$cfg_or('nudge_visible', 4)) * 1000;    // floor 1s
        $nudge_max_shows = max(0, (int)$cfg_or('nudge_max_shows', 3));   // 0 = unlimited
        $nudge_stop_open = (int)$cfg_or('nudge_stop_after_open', 1) ? 'true' : 'false';

        // Escalation → chat-bubble greeting
        $nudge_bubble_enabled     = (int)$cfg_or('nudge_bubble_enabled', 1) ? 'true' : 'false';
        $nudge_escalate_after     = max(0, (int)$cfg_or('nudge_escalate_after', 2));
        $nudge_bubble_visible_ms  = max(2, (int)$cfg_or('nudge_bubble_visible', 6)) * 1000;
        $nudge_bubble_dots_ms     = max(0, (int)$cfg_or('nudge_bubble_dots', 1500)); // already ms
        $nudge_bubble_texts_raw = (string)$cfg_or('nudge_bubble_texts', "");
        $nudge_bubble_texts_arr = array_values(array_filter(array_map('trim', preg_split('/\r\n|\r|\n/', $nudge_bubble_texts_raw))));
        $nudge_bubble_texts_json = addslashes(json_encode($nudge_bubble_texts_arr, JSON_UNESCAPED_UNICODE));

        // Load CUSTOM profile fields via shared helper in locallib.php.
        $profiledata = block_ai_trainer_get_user_profile_data($USER);

        $user_id     = $profiledata['user_id'];
        $user_name   = addslashes($profiledata['user_name']);
        $gender      = addslashes($profiledata['gender']);
        $location    = addslashes($profiledata['location']);
        $position    = addslashes($profiledata['position']);
        $grade       = addslashes($profiledata['grade']);
        $department  = addslashes($profiledata['department']);
        $point       = addslashes($profiledata['point']);
        $area        = addslashes($profiledata['area']);
        $regional    = addslashes($profiledata['regional']);
        $course_id   = (int)$COURSE->id;
        $course_name = addslashes($COURSE->fullname ?? 'Dashboard');
        $sesskey     = sesskey();

        $is_quiz_locked    = block_ai_trainer_has_active_quiz($user_id);
        $quiz_locked_js    = $is_quiz_locked ? 'true' : 'false';
        $quiz_status_url   = json_encode($CFG->wwwroot . '/blocks/ai_trainer/quiz_status.php');
        $quiz_lock_msg_raw = block_ai_trainer_get_quiz_lock_message();
        $quiz_lock_msg_js  = json_encode($quiz_lock_msg_raw, JSON_UNESCAPED_UNICODE);

        // Do not mint/expose a backend JWT while the user has an active quiz attempt.
        $jwt = $is_quiz_locked ? '' : block_ai_trainer_mint_user_jwt($USER, $profiledata);

        $this->content->text = <<<HTML
<style>
    .block_ai_trainer,
    .block_ai_trainer .card,
    .block_ai_trainer .card-body {
        display: none !important;
        margin: 0 !important;
        padding: 0 !important;
        border: none !important;
        background: transparent !important;
        box-shadow: none !important;
        min-height: 0 !important;
        height: 0 !important;
    }
</style>

<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/animate.css/4.1.1/animate.min.css"/>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"/>
<link rel="stylesheet" href="{$CFG->wwwroot}/blocks/ai_trainer/static/style.css?v={$asset_ver}">

<script>
    var MOODLE_USER_ID     = {$user_id};
    var MOODLE_USER_NAME   = "{$user_name}";
    var MOODLE_GENDER      = "{$gender}";
    var MOODLE_DEPT        = "{$department}";
    var MOODLE_LOCATION    = "{$location}";
    var MOODLE_POSITION    = "{$position}";
    var MOODLE_GRADE       = "{$grade}";
    var MOODLE_POINT       = "{$point}";
    var MOODLE_AREA        = "{$area}";
    var MOODLE_REGIONAL    = "{$regional}";
    var MOODLE_COURSE_ID   = {$course_id};
    var MOODLE_COURSE_NAME = "{$course_name}";
    var MOODLE_SESSKEY     = "{$sesskey}";
    var MOODLE_JWT         = "{$jwt}";
    var API_BASE_URL       = "{$BASE_URL}";
    var AVA_NUDGE_ENABLED         = {$nudge_enabled};
    var AVA_NUDGE_TEXT            = "{$nudge_text}";
    var AVA_NUDGE_INTERVAL_MS     = {$nudge_interval_ms};
    var AVA_NUDGE_VISIBLE_MS      = {$nudge_visible_ms};
    var AVA_NUDGE_MAX_SHOWS       = {$nudge_max_shows};
    var AVA_NUDGE_STOP_AFTER_OPEN = {$nudge_stop_open};
    var AVA_NUDGE_BUBBLE_ENABLED     = {$nudge_bubble_enabled};
    var AVA_NUDGE_ESCALATE_AFTER     = {$nudge_escalate_after};
    var AVA_NUDGE_BUBBLE_VISIBLE_MS  = {$nudge_bubble_visible_ms};
    var AVA_NUDGE_BUBBLE_DOTS_MS     = {$nudge_bubble_dots_ms};
    var AVA_NUDGE_BUBBLE_TEXTS       = "{$nudge_bubble_texts_json}";
    var AVA_QUIZ_LOCKED              = {$quiz_locked_js};
    var AVA_QUIZ_STATUS_URL          = {$quiz_status_url};
    var AVA_QUIZ_LOCK_MSG            = {$quiz_lock_msg_js};
</script>

<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="{$CFG->wwwroot}/blocks/ai_trainer/static/script.js?v={$asset_ver}"></script>
HTML;

        $this->content->footer = '';
        return $this->content;
    }
}
