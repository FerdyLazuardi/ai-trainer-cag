<?php
$string['pluginname']            = 'AI Trainer';
$string['ai_trainer:addinstance']   = 'Add AI Trainer block';
$string['ai_trainer:myaddinstance'] = 'Add AI Trainer block to my page';

// Settings page.
$string['settings_heading']      = 'Ava Chatbot backend';
$string['settings_heading_desc'] = 'Configure the connection between this Moodle block and the Ava RAG backend.';
$string['backend_url']           = 'Backend URL';
$string['backend_url_desc']      = 'Base URL of the Ava backend API (no trailing slash). Example: https://your-backend.example.com';
$string['jwt_secret']            = 'JWT shared secret';
$string['jwt_secret_desc']       = 'Shared secret used to sign the JWT. Must match JWT_SECRET in the backend .env exactly (min 32 chars).';
$string['token_ttl']             = 'Token lifetime (seconds)';
$string['token_ttl_desc']        = 'How long each generated JWT stays valid. Default 36000 (10 hours).';

// Attention nudge ("Ask AI Trainer" bubble).
$string['nudge_heading']          = 'Attention nudge';
$string['nudge_heading_desc']     = 'A small "Ask AI Trainer" bubble that pops out next to the floating button to make users notice the assistant. All timings below apply per page load.';
$string['nudge_enabled']          = 'Enable nudge bubble';
$string['nudge_enabled_desc']     = 'Show the "Ask AI Trainer" bubble periodically while the chat is closed.';
$string['nudge_text']             = 'Nudge text';
$string['nudge_text_desc']        = 'The text shown inside the bubble. Default: Ask AI Trainer';
$string['nudge_interval']         = 'Interval between appearances (seconds)';
$string['nudge_interval_desc']    = 'How long to wait between bubble appearances. Default 45. Values below 5 are treated as 5.';
$string['nudge_visible']          = 'Visible duration (seconds)';
$string['nudge_visible_desc']     = 'How long each bubble stays on screen before fading out. Default 4.';
$string['nudge_max_shows']        = 'Max appearances per page';
$string['nudge_max_shows_desc']   = 'Stop showing the bubble after this many appearances on one page load. 0 = unlimited. Default 3.';
$string['nudge_stop_after_open']  = 'Stop after user opens chat';
$string['nudge_stop_after_open_desc'] = 'Once a user has opened the chat at least once (remembered in their browser), never show the bubble to them again. Recommended: users who already know the assistant exists do not need reminding.';

// Escalation: chat-bubble greeting.
$string['nudge_bubble_heading']       = 'Escalation: chat bubble';
$string['nudge_bubble_heading_desc']  = 'When the plain "Ask AI Trainer" label keeps getting ignored, the nudge can escalate to a livelier chat-bubble greeting (typing dots, then a message) to catch more attention. Both nudges share one scheduler, so they never appear at the same time.';
$string['nudge_bubble_enabled']       = 'Enable chat-bubble escalation';
$string['nudge_bubble_enabled_desc']  = 'Allow the nudge to escalate from the plain label to a chat-bubble greeting.';
$string['nudge_escalate_after']       = 'Escalate after N label appearances';
$string['nudge_escalate_after_desc']  = 'How many times the plain label shows before switching to the chat bubble. Default 2 (label twice, then bubble). Set 0 to use the bubble from the very first appearance.';
$string['nudge_bubble_texts']         = 'Greeting messages';
$string['nudge_bubble_texts_desc']    = 'One message per line. A random line is picked each time the bubble appears. Emoji are allowed. If left empty, a built-in default set is used.';
$string['nudge_bubble_visible']       = 'Bubble visible duration (seconds)';
$string['nudge_bubble_visible_desc']  = 'How long the chat bubble stays on screen (including the dots phase). Default 6.';
$string['nudge_bubble_dots']          = 'Typing-dots duration (milliseconds)';
$string['nudge_bubble_dots_desc']     = 'How long the typing dots show before the greeting text appears, in milliseconds. Default 1500 (1.5s). Set 0 to skip the dots and show text immediately.';

// Display placement control.
$string['display_locations']      = 'Show Ava on';
$string['display_locations_desc'] = 'Tick the pages where the Ava chatbot should appear. You can select any combination (e.g. dashboard + inside courses). "Everywhere" overrides the others. Changes apply immediately — no reinstall needed.';
$string['loc_dashboard']          = 'Dashboard (My home)';
$string['loc_course']             = 'Course list & catalog (not inside course content/tests)';
$string['loc_site']               = 'Site front page';
$string['loc_everywhere']         = 'Everywhere (all pages)';

// Cohort access control.
$string['allowed_cohorts']        = 'Allowed Cohorts';
$string['allowed_cohorts_desc']   = 'Select one or more cohorts that are allowed to access this AI Trainer. Leave empty to allow all users. Hold Ctrl (Windows) or Command (Mac) to select multiple.';

// Quiz & exam lock.
$string['quiz_lock_heading']        = 'Quiz & exam lock';
$string['quiz_lock_heading_desc']   = 'Lock AI Trainer chat whenever a user has an active (in-progress) quiz or exam attempt, including across multiple browser tabs.';
$string['quiz_lock_enabled']          = 'Lock during active quiz attempts';
$string['quiz_lock_enabled_desc']     = 'When enabled, users with any active quiz attempt see a disabled AI Trainer button and lock notice bubble instead of being able to open chat until they submit the attempt.';
$string['quiz_lock_bubble_text']      = 'Lock notice bubble text';
$string['quiz_lock_bubble_text_desc'] = 'Message shown inside the notice bubble when AI Trainer is locked during an active quiz or exam. Leave empty to use the default message.';
$string['quiz_lock_message']          = 'Ai Trainer tidak dapat dipakai, selesaikan ujian terlebih dahulu';
