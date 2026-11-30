<?php
defined('MOODLE_INTERNAL') || die();

/**
 * Auto-place the ai_trainer block site-wide on first install so it appears
 * on every page without an admin having to add it manually.
 */
function xmldb_block_ai_trainer_install() {
    global $DB;

    if ($DB->record_exists('block_instances', ['blockname' => 'ai_trainer'])) {
        return true;
    }

    $syscontext = context_system::instance();

    $DB->insert_record('block_instances', (object)[
        'blockname'         => 'ai_trainer',
        'parentcontextid'   => $syscontext->id,
        'showinsubcontexts' => 1,
        'requiredbytheme'   => 0,
        'pagetypepattern'   => '*',
        'subpagepattern'    => null,
        'defaultregion'     => 'side-pre',
        'defaultweight'     => -10,
        'timecreated'       => time(),
        'timemodified'      => time(),
        'configdata'        => ''
    ]);

    return true;
}
