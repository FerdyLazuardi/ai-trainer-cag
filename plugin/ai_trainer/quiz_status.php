<?php
define('AJAX_SCRIPT', true);

require_once(__DIR__ . '/../../config.php');
require_once(__DIR__ . '/locallib.php');

require_login(null, false);
require_sesskey();

header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store, no-cache, must-revalidate, max-age=0');

if (isguestuser() || !block_ai_trainer_user_allowed_by_cohort((int)$USER->id)) {
    echo json_encode([
        'locked' => true,
        'jwt'    => '',
    ]);
    exit;
}

$locked = block_ai_trainer_has_active_quiz((int)$USER->id);
$jwt = '';
$message = '';

if ($locked) {
    $message = block_ai_trainer_get_quiz_lock_message();
} else {
    $profiledata = block_ai_trainer_get_user_profile_data($USER);
    $jwt = block_ai_trainer_mint_user_jwt($USER, $profiledata);
}

echo json_encode([
    'locked'  => $locked,
    'jwt'     => $jwt,
    'message' => $message,
]);
