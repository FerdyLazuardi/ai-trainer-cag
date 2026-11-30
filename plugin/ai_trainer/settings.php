<?php
defined('MOODLE_INTERNAL') || die();

if ($ADMIN->fulltree) {
    global $DB;

    $settings->add(new admin_setting_heading(
        'block_ai_trainer_heading',
        get_string('settings_heading', 'block_ai_trainer'),
        get_string('settings_heading_desc', 'block_ai_trainer')
    ));

    // Backend base URL (no trailing slash needed).
    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/backend_url',
        get_string('backend_url', 'block_ai_trainer'),
        get_string('backend_url_desc', 'block_ai_trainer'),
        'https://ai-trainer.lifeatamartha.com',
        PARAM_URL
    ));

    // Shared JWT secret — must match JWT_SECRET in the backend .env.
    $settings->add(new admin_setting_configpasswordunmask(
        'block_ai_trainer/jwt_secret',
        get_string('jwt_secret', 'block_ai_trainer'),
        get_string('jwt_secret_desc', 'block_ai_trainer'),
        'your-super-secret-jwt-key-for-local-dev'
    ));

    // JWT lifetime in seconds. Default 36000 = 10 hours.
    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/token_ttl',
        get_string('token_ttl', 'block_ai_trainer'),
        get_string('token_ttl_desc', 'block_ai_trainer'),
        '36000',
        PARAM_INT
    ));

    // ── Attention nudge ("Ask AI Trainer" bubble) ─────────────────────────
    $settings->add(new admin_setting_heading(
        'block_ai_trainer_nudge_heading',
        get_string('nudge_heading', 'block_ai_trainer'),
        get_string('nudge_heading_desc', 'block_ai_trainer')
    ));

    $settings->add(new admin_setting_configcheckbox(
        'block_ai_trainer/nudge_enabled',
        get_string('nudge_enabled', 'block_ai_trainer'),
        get_string('nudge_enabled_desc', 'block_ai_trainer'),
        1
    ));

    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/nudge_text',
        get_string('nudge_text', 'block_ai_trainer'),
        get_string('nudge_text_desc', 'block_ai_trainer'),
        'Ask AI Trainer',
        PARAM_TEXT
    ));

    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/nudge_interval',
        get_string('nudge_interval', 'block_ai_trainer'),
        get_string('nudge_interval_desc', 'block_ai_trainer'),
        '45',
        PARAM_INT
    ));

    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/nudge_visible',
        get_string('nudge_visible', 'block_ai_trainer'),
        get_string('nudge_visible_desc', 'block_ai_trainer'),
        '4',
        PARAM_INT
    ));

    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/nudge_max_shows',
        get_string('nudge_max_shows', 'block_ai_trainer'),
        get_string('nudge_max_shows_desc', 'block_ai_trainer'),
        '3',
        PARAM_INT
    ));

    $settings->add(new admin_setting_configcheckbox(
        'block_ai_trainer/nudge_stop_after_open',
        get_string('nudge_stop_after_open', 'block_ai_trainer'),
        get_string('nudge_stop_after_open_desc', 'block_ai_trainer'),
        1
    ));

    // ── Escalation: chat-bubble greeting ─────────────────────────────────
    $settings->add(new admin_setting_heading(
        'block_ai_trainer_nudge_bubble_heading',
        get_string('nudge_bubble_heading', 'block_ai_trainer'),
        get_string('nudge_bubble_heading_desc', 'block_ai_trainer')
    ));

    $settings->add(new admin_setting_configcheckbox(
        'block_ai_trainer/nudge_bubble_enabled',
        get_string('nudge_bubble_enabled', 'block_ai_trainer'),
        get_string('nudge_bubble_enabled_desc', 'block_ai_trainer'),
        1
    ));

    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/nudge_escalate_after',
        get_string('nudge_escalate_after', 'block_ai_trainer'),
        get_string('nudge_escalate_after_desc', 'block_ai_trainer'),
        '2',
        PARAM_INT
    ));

    $settings->add(new admin_setting_configtextarea(
        'block_ai_trainer/nudge_bubble_texts',
        get_string('nudge_bubble_texts', 'block_ai_trainer'),
        get_string('nudge_bubble_texts_desc', 'block_ai_trainer'),
        "Butuh bantuan? Tanya aku aja \u2728\nLagi belajar materi apa? Aku siap bantu \ud83d\ude80\nAda yang mau ditanyain soal materi ini? \ud83d\udcac\nStuck sama materinya? Coba tanya aku \ud83d\udc4b",
        PARAM_TEXT
    ));

    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/nudge_bubble_visible',
        get_string('nudge_bubble_visible', 'block_ai_trainer'),
        get_string('nudge_bubble_visible_desc', 'block_ai_trainer'),
        '6',
        PARAM_INT
    ));

    $settings->add(new admin_setting_configtext(
        'block_ai_trainer/nudge_bubble_dots',
        get_string('nudge_bubble_dots', 'block_ai_trainer'),
        get_string('nudge_bubble_dots_desc', 'block_ai_trainer'),
        '1500',
        PARAM_INT
    ));

    // Where Ava should appear. Checkboxes — tick any combination (e.g.
    // dashboard + courses). The block instance is pinned site-wide on install,
    // but get_content() reads this setting and renders nothing on pages NOT
    // ticked here. Stored as a comma-separated list of the checked keys, which
    // get_content() splits on ','.
    $settings->add(new admin_setting_configmulticheckbox(
        'block_ai_trainer/display_locations',
        get_string('display_locations', 'block_ai_trainer'),
        get_string('display_locations_desc', 'block_ai_trainer'),
        ['dashboard' => 1, 'course' => 1],   // default: dashboard + inside courses ticked
        [
            'dashboard'  => get_string('loc_dashboard', 'block_ai_trainer'),
            'course'     => get_string('loc_course', 'block_ai_trainer'),
            'site'       => get_string('loc_site', 'block_ai_trainer'),
            'everywhere' => get_string('loc_everywhere', 'block_ai_trainer'),
        ]
    ));

    // Cohort access control — restrict Ava to members of selected cohorts.
    // Leave empty (default) to allow all users. Multi-select populated from
    // the {cohort} table; get_content() checks {cohort_members} via SQL.
    $cohorts = $DB->get_records('cohort', array(), 'name ASC');
    $options = array();
    if (!empty($cohorts)) {
        foreach ($cohorts as $cohort) {
            $options[$cohort->id] = format_string($cohort->name);
        }
    }

    $settings->add(new admin_setting_configmultiselect(
        'block_ai_trainer/allowed_cohorts',
        get_string('allowed_cohorts', 'block_ai_trainer'),
        get_string('allowed_cohorts_desc', 'block_ai_trainer'),
        array(),
        $options
    ));

    // ── Quiz & Exam lock ────────────────────────────────────────────────────
    $settings->add(new admin_setting_heading(
        'block_ai_trainer_quiz_lock_heading',
        get_string('quiz_lock_heading', 'block_ai_trainer'),
        get_string('quiz_lock_heading_desc', 'block_ai_trainer')
    ));

    $settings->add(new admin_setting_configcheckbox(
        'block_ai_trainer/quiz_lock_enabled',
        get_string('quiz_lock_enabled', 'block_ai_trainer'),
        get_string('quiz_lock_enabled_desc', 'block_ai_trainer'),
        1
    ));

    $settings->add(new admin_setting_configtextarea(
        'block_ai_trainer/quiz_lock_message',
        get_string('quiz_lock_bubble_text', 'block_ai_trainer'),
        get_string('quiz_lock_bubble_text_desc', 'block_ai_trainer'),
        'Ai Trainer tidak dapat dipakai, selesaikan ujian terlebih dahulu',
        PARAM_TEXT
    ));
}
