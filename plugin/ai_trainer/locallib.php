<?php
defined('MOODLE_INTERNAL') || die();

/**
 * Check whether the user currently has any active (in-progress, non-preview)
 * quiz attempt in Moodle.
 *
 * @param int $userid Moodle user ID.
 * @return bool True when AI Trainer should be locked due to an active quiz.
 */
function block_ai_trainer_has_active_quiz($userid) {
    global $DB;

    $userid = (int)$userid;
    if ($userid <= 0) {
        return false;
    }

    // Treat unset ('false') as enabled so locking works immediately after upgrade/deploy.
    $enabled = get_config('block_ai_trainer', 'quiz_lock_enabled');
    if ($enabled !== false && $enabled !== null && $enabled !== '' && (int)$enabled === 0) {
        return false;
    }

    return $DB->record_exists_sql(
        "SELECT 1
           FROM {quiz_attempts} qa
          WHERE qa.userid = :userid
            AND qa.state = :state
            AND qa.preview = 0",
        [
            'userid' => $userid,
            'state'  => 'inprogress',
        ]
    );
}

/**
 * Return the configured notice message shown in the quiz-lock bubble,
 * falling back to the default language string when unset or blank.
 *
 * @return string
 */
function block_ai_trainer_get_quiz_lock_message() {
    $configured = get_config('block_ai_trainer', 'quiz_lock_message');
    if ($configured !== false && $configured !== null && trim((string)$configured) !== '') {
        return trim((string)$configured);
    }
    return get_string('quiz_lock_message', 'block_ai_trainer');
}

/**
 * Check whether the user passes the plugin's Allowed Cohorts gate.
 *
 * @param int $userid Moodle user ID.
 * @return bool
 */
function block_ai_trainer_user_allowed_by_cohort($userid) {
    global $DB;

    if (is_siteadmin($userid)) {
        return true;
    }

    $allowed_cohorts_raw = get_config('block_ai_trainer', 'allowed_cohorts');
    if (empty($allowed_cohorts_raw) || trim($allowed_cohorts_raw) === '') {
        return true;
    }

    $raw_ids = explode(',', trim($allowed_cohorts_raw, ' ,'));
    $allowed_ids = [];
    foreach ($raw_ids as $id) {
        $clean_id = (int)trim($id);
        if ($clean_id > 0) {
            $allowed_ids[] = $clean_id;
        }
    }

    if (empty($allowed_ids)) {
        return true;
    }

    list($insql, $params) = $DB->get_in_or_equal($allowed_ids, SQL_PARAMS_NAMED);
    $params['userid'] = (int)$userid;

    $sql = "SELECT COUNT(id)
              FROM {cohort_members}
             WHERE userid = :userid AND cohortid $insql";

    return $DB->count_records_sql($sql, $params) > 0;
}

/**
 * Generate an HS256 JWT token using pure PHP (compatible with PHP 7.2+).
 *
 * @param array $payload JWT claims.
 * @param string $secret Shared HS256 secret.
 * @return string
 */
function block_ai_trainer_generate_jwt(array $payload, $secret) {
    // Plain closure (not an arrow fn) so this parses on PHP 7.2/7.3.
    $b64 = function($d) {
        return rtrim(strtr(base64_encode($d), '+/', '-_'), '=');
    };
    $header      = $b64(json_encode(['alg' => 'HS256', 'typ' => 'JWT']));
    $payload_enc = $b64(json_encode($payload));
    $sig         = $b64(hash_hmac('sha256', "$header.$payload_enc", $secret, true));
    return "$header.$payload_enc.$sig";
}

/**
 * Extract custom profile fields and session_id metadata for a Moodle user.
 *
 * @param stdClass $user Moodle $USER object.
 * @return array
 */
function block_ai_trainer_get_user_profile_data($user) {
    global $CFG;

    require_once($CFG->dirroot . '/user/profile/lib.php');
    profile_load_custom_fields($user);
    $p = $user->profile ?? [];

    $user_id    = (int)$user->id;
    $first_name = trim($user->firstname ?? '');
    $last_name  = trim($user->lastname ?? '');
    $full_name  = trim("$first_name $last_name");

    $gender     = (string)($p['gender'] ?? $p['Gender'] ?? '');
    $location   = (string)($p['location'] ?? $p['Location'] ?? '');
    $position   = (string)($p['position'] ?? $p['Position'] ?? '');
    $grade      = (string)($p['grade'] ?? $p['Grade'] ?? '');
    $department = (string)($p['department'] ?? $p['Department'] ?? '');
    $point      = (string)($p['point'] ?? $p['Point'] ?? '');
    $area       = (string)($p['area'] ?? $p['Area'] ?? '');
    $regional   = (string)($p['regional'] ?? $p['Regional'] ?? '');

    // conversation_id format: {user_id}_{fullname}_{location}_{position}_{point} (truncated to 64 chars max)
    // MUST match getSessionId() in script.js byte-for-byte, else chat history
    // and ownership split. Slug = lowercase, spaces->underscores.
    $slugify = function($val, $fallback) {
        $s = strtolower(preg_replace('/\s+/', '_', trim($val ?? '')));
        return $s !== '' ? $s : $fallback;
    };

    $name_slug  = $slugify($full_name, 'user');
    $loc_slug   = $slugify($location, 'na');
    $pos_slug   = $slugify($position, 'na');
    $point_slug = $slugify($point, 'na');

    $session_id_raw   = "{$user_id}_{$name_slug}_{$loc_slug}_{$pos_slug}_{$point_slug}";
    $user_id_readable = substr($session_id_raw, 0, 64);

    return [
        'user_id'          => $user_id,
        'full_name'        => $full_name,
        'user_name'        => $full_name !== '' ? $full_name : 'User',
        'gender'           => $gender,
        'location'         => $location,
        'position'         => $position,
        'grade'            => $grade,
        'department'       => $department,
        'point'            => $point,
        'area'             => $area,
        'regional'         => $regional,
        'user_id_readable' => $user_id_readable,
    ];
}

/**
 * Mint an HS256 JWT for the given Moodle user and extracted profile data.
 *
 * @param stdClass $user Moodle $USER object.
 * @param array $profiledata Output from block_ai_trainer_get_user_profile_data().
 * @return string
 */
function block_ai_trainer_mint_user_jwt($user, array $profiledata) {
    $jwt_secret = get_config('block_ai_trainer', 'jwt_secret');
    if (empty($jwt_secret)) {
        // Must match JWT_SECRET in the backend .env.
        $jwt_secret = 'your-super-secret-jwt-key-for-local-dev';
    }

    $token_ttl = (int)get_config('block_ai_trainer', 'token_ttl');
    if ($token_ttl <= 0) {
        $token_ttl = 36000; // default 10 hours
    }

    return block_ai_trainer_generate_jwt([
        'user_id'    => $profiledata['user_id'],
        'session_id' => $profiledata['user_id_readable'],
        'username'   => !empty($user->username) ? $user->username : 'User',
        'fullname'   => $profiledata['full_name'],
        'role'       => 'moodle_user',
        'gender'     => $profiledata['gender'],
        'dept'       => $profiledata['department'],
        'location'   => $profiledata['location'],
        'position'   => $profiledata['position'],
        'grade'      => $profiledata['grade'],
        'point'      => $profiledata['point'],
        'area'       => $profiledata['area'],
        'regional'   => $profiledata['regional'],
        'iat'        => time(),
        'exp'        => time() + $token_ttl,
    ], $jwt_secret);
}
