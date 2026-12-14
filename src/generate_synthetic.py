"""Create a labelled synthetic application-support incident dataset.

Four layers (see Step 3 of the implementation guide):
  1. Scenarios  - real problems seen in support work (9 per category)
  2. Templates  - 3-5 different wordings per scenario, with blanks like {app}
  3. Variation  - informal starts/endings and the odd typo
  4. Labels     - priority from the ITIL impact x urgency matrix, with impact and
                  urgency following clues in the text, plus 10% analyst noise

Run:  python src/generate_synthetic.py
"""
import pathlib
import random

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
N_INCIDENTS = 8000

random.seed(42)  # same "random" data every run, so results can be repeated

APPS = ["Payroll portal", "Customer portal", "Billing system", "CRM", "HR app",
        "Order management", "Reporting dashboard", "Inventory system", "Claims portal",
        "Procurement app", "Expense tool", "Loan origination system", "Vendor portal",
        "Ticket booking app", "Mobile banking app", "Warehouse app"]
JOBS = ["EOD settlement", "payroll export", "invoice generation", "data sync",
        "GL posting", "customer extract", "stock reconciliation", "month-end close",
        "statement generation", "nightly backup", "ETL load", "report refresh"]
SITES = ["Bangalore", "Chennai", "Riyadh", "Pune", "Dubai", "Hyderabad", "Jeddah", "Mumbai"]
ENVS = ["PROD", "production", "prod", "live"]
BROWSERS = ["Chrome", "Edge", "Firefox", "Safari"]
ORA = ["01653", "00060", "12541", "01555", "00054", "12170", "01017"]
HTTP = ["500", "502", "503", "504"]
TABLES = ["ORDERS", "INVOICE_LINES", "CUSTOMER", "PAYMENTS", "EMP_MASTER", "STOCK_TXN"]
FIELDS = ["date of birth", "IBAN", "tax code", "address", "cost centre", "unit price"]
TARGETS = ["SAP", "Salesforce", "the data warehouse", "the payment gateway",
           "the SMS gateway", "the bank API", "Oracle EBS", "the courier API"]
TIMES = ["9am", "this morning", "10:30", "last night", "2 hours", "yesterday evening"]

# Each category: (default team, list of scenarios)
# Each scenario: ([3-5 wordings], resolution note, base impact)
SCENARIOS = {
    "Login/Access": ("App Support L1", [
        (["Unable to login to {app}, getting 'invalid credentials'",
          "{app} says username or password incorrect but password is correct",
          "Cannot log into {app}, credentials rejected",
          "login failing on {app} with invalid user/password message"],
         "Password reset and account unlocked in AD.", "Medium"),
        (["{app} SSO redirect loop after entering password",
          "Single sign-on for {app} keeps bouncing back to the login page",
          "{app} stuck in endless redirect between SSO and home page",
          "after MFA approval {app} sends me back to sign-in again and again"],
         "Cleared stale SSO session; user re-authenticated.", "Medium"),
        (["Need access to {app} reports module for new joiner",
          "Please grant {app} read access to new team member",
          "New employee requires a role in {app} to approve requests",
          "access request: add user to {app} finance group"],
         "Role added after manager approval.", "Low"),
        (["Account locked in {app} after too many attempts",
          "{app} account is locked out, cannot sign in",
          "user locked out of {app}, says contact administrator",
          "my {app} id got locked this morning"],
         "Account unlocked; user advised on password policy.", "Low"),
        (["MFA code not accepted when signing in to {app}",
          "{app} two-factor OTP always invalid",
          "Not receiving the OTP SMS for {app} login",
          "authenticator push for {app} never arrives"],
         "MFA device re-registered for the user.", "Medium"),
        (["{app} password expired and reset link not working",
          "Reset password email for {app} never arrives",
          "forgot password page of {app} gives error",
          "password reset token for {app} shows as expired immediately"],
         "Reset link reissued; mail relay delay cleared.", "Low"),
        (["User can log in to {app} but sees 'access denied' on every page",
          "{app} shows 403 forbidden after login",
          "Permission denied when opening dashboard in {app}",
          "{app} home loads but all menus are greyed out, no permissions"],
         "Missing group membership restored in role mapping.", "Medium"),
        (["Session in {app} expires after one minute and logs me out",
          "{app} keeps logging users out randomly",
          "getting kicked out of {app} session every few minutes",
          "{app} session timeout much shorter than normal"],
         "Session timeout config corrected on app server.", "Medium"),
        (["Service account for {app} disabled, interface cannot authenticate",
          "{app} technical user password expired, integrations failing to log in",
          "LDAP bind failing for {app} service account",
          "system user of {app} locked, background logins rejected"],
         "Service account re-enabled and password rotated in vault.", "High"),
    ]),
    "Batch Job Failure": ("App Support L2", [
        (["Nightly {job} job failed in {app}, status ABORTED",
          "{job} job in {app} ended with ABORTED status last night",
          "{app} overnight {job} run aborted",
          "Failure alert: {job} job for {app} terminated abnormally"],
         "Restarted job after clearing lock file; completed successfully.", "High"),
        (["{job} batch did not start as scheduled for {app}",
          "Scheduled {job} for {app} never kicked off",
          "{app} {job} missed its schedule, no run in history",
          "the {job} batch for {app} has not triggered today"],
         "Scheduler agent restarted; job triggered manually.", "Medium"),
        (["{app} {job} job stuck in running state since {time}",
          "{job} for {app} running for hours without finishing",
          "{app} batch {job} hung, no progress in logs",
          "{job} job of {app} shows RUNNING since {time} with no output"],
         "Killed hung process and re-ran job with smaller batch size.", "Medium"),
        (["{job} job in {app} failed with file not found on input folder",
          "{app} {job} could not find the input file from upstream",
          "Input file missing for {job}, {app} job errored out",
          "{job} for {app} failed - source file not received"],
         "Upstream file re-sent by source team; job re-run.", "Medium"),
        (["{job} completed in {app} but output file is empty",
          "{app} {job} finished OK but produced zero records",
          "{job} output from {app} has 0 rows",
          "empty extract generated by {job} in {app}"],
         "Wrong business date parameter fixed; job re-run.", "Medium"),
        (["{app} {job} failed due to disk space full on batch server",
          "{job} job crashed with 'no space left on device' in {app}",
          "batch server filesystem 100% and {job} for {app} failed",
          "{job} for {app} error: write failed, disk full"],
         "Old logs archived to free space; job restarted.", "High"),
        (["{job} job in {app} failed with ORA-{code} during load",
          "{app} {job} terminated with database error ORA-{code}",
          "Database error ORA-{code} reported by {job} step in {app}",
          "{job} for {app} aborted at DB insert step"],
         "DB issue fixed by DBA; failed step restarted from checkpoint.", "High"),
        (["{job} running twice in {app}, duplicate output generated",
          "{app} {job} triggered two times today",
          "Duplicate {job} execution detected in {app} scheduler",
          "{job} ran again by mistake and created double entries in {app}"],
         "Duplicate schedule removed; duplicate output purged.", "Medium"),
        (["{app} {job} taking much longer than usual and missing SLA",
          "{job} still not complete, normally finishes by 6am",
          "{job} in {app} breaching batch window",
          "{app} {job} slow tonight, SLA at risk"],
         "Stale statistics refreshed; job finished within window.", "Medium"),
    ]),
    "Performance/Slowness": ("App Support L2", [
        (["{app} is very slow, pages taking more than {secs} seconds to load",
          "{app} screens load extremely slowly",
          "{app} takes {secs}s to open any page",
          "Very poor response time in {app} today"],
         "High CPU on app server; restarted service and added alert.", "Medium"),
        (["Timeout error while generating report in {app}",
          "{app} report keeps timing out before it finishes",
          "Report generation in {app} spins then times out",
          "Gateway timeout while running monthly report on {app}"],
         "Query optimised and report timeout increased.", "Medium"),
        (["{app} hanging for all users in {site} office",
          "{app} frozen for everyone at {site}",
          "{site} users say {app} not responding at all",
          "whole {site} branch reports {app} hangs"],
         "Load balancer node removed from pool; traffic normal.", "High"),
        (["Search in {app} takes forever to return results",
          "{app} search function very slow",
          "Looking up a customer in {app} takes minutes",
          "{app} search spinning for {secs} seconds"],
         "Search index rebuilt; response back to normal.", "Medium"),
        (["{app} slow only in {browser}, other browsers fine",
          "{app} lagging badly on {browser}",
          "{browser} users complain {app} is sluggish",
          "screens in {app} freeze for a while in {browser}"],
         "Browser cache and extension conflict cleared; KB updated.", "Low"),
        (["{app} memory usage high and response degrading over the day",
          "{app} gets slower every hour until restart",
          "App server for {app} running out of heap, very slow",
          "{app} JVM heap near 100%, users experiencing lag"],
         "Memory leak workaround: scheduled restart; fix raised with vendor.", "Medium"),
        (["Saving a record in {app} takes {secs} seconds",
          "{app} submit button takes ages to respond",
          "Every save in {app} is very slow since {time}",
          "{app} transactions very slow to commit"],
         "Slow DB query tuned with new index.", "Medium"),
        (["{app} mobile version very slow over VPN",
          "{app} crawling when connected through VPN",
          "remote users on VPN say {app} is unusable slow",
          "VPN users at {site} experiencing lag on {app}"],
         "VPN split tunnel updated to route app traffic directly.", "Medium"),
        (["{app} dashboard widgets not loading, keep buffering",
          "{app} charts take very long to render",
          "{app} home dashboard stuck loading",
          "the {app} landing page widgets load forever"],
         "Dashboard cache warmed and slow widget disabled.", "Low"),
    ]),
    "Database Error": ("Database Team", [
        (["{app} showing ORA-{code} error on save",
          "Getting ORA-{code} when saving in {app}",
          "{app} save fails with Oracle error {code}",
          "error ORA-{code} popping up in {app} while submitting"],
         "Tablespace extended by DBA; saves working.", "Medium"),
        (["Deadlock errors in {app} logs, transactions failing",
          "{app} transactions fail with deadlock detected",
          "Deadlock victim errors in {app}",
          "frequent deadlocks on {table} table from {app}"],
         "Blocking session killed; index added to reduce locking.", "Medium"),
        (["{app} cannot connect to database, connection pool exhausted",
          "{app} error: unable to get connection from pool",
          "All DB connections used up in {app}",
          "{app} JDBC pool maxed out, cannot reach database"],
         "Connection pool size increased and leaking connections fixed.", "High"),
        (["Table {table} locked, {app} updates waiting",
          "{app} updates hanging because {table} table is locked",
          "Row lock contention on {table} slowing {app}",
          "lock wait timeout on {table} in {app}"],
         "Long-running lock holder session terminated.", "Medium"),
        (["{app} database is down, application shows DB unavailable",
          "Database for {app} not reachable",
          "{app} says database server is not responding",
          "DB instance behind {app} went down"],
         "DB instance restarted after archive log area cleared.", "High"),
        (["Unique constraint violated error in {app} when inserting {table}",
          "{app} duplicate key error on {table}",
          "{app} insert failing: primary key violation",
          "constraint violation on {table} from {app}"],
         "Sequence reset above current max value.", "Medium"),
        (["{app} query fails with snapshot too old",
          "{app} long query errors with ORA-01555",
          "snapshot too old error in {app} extract",
          "{app} read consistency error on long report query"],
         "Undo retention increased; query rescheduled off-peak.", "Low"),
        (["Database replication lag, {app} showing stale data",
          "{app} read replica far behind primary",
          "{app} data on standby DB not up to date",
          "replication delay of hours on {app} reporting database"],
         "Replication process restarted and caught up.", "Medium"),
        (["{app} DB backup failed last night",
          "RMAN backup of {app} database errored",
          "{app} database backup job reported failure",
          "no successful DB backup of {app} for two days"],
         "Backup destination remounted; backup re-run successfully.", "Medium"),
    ]),
    "Integration/API Error": ("Middleware/Integration Team", [
        (["Orders not flowing from {app} to {target}, API returns {http}",
          "{app} to {target} interface failing with HTTP {http}",
          "{target} API responding {http} to {app} requests",
          "integration from {app} into {target} broken, error {http}"],
         "Restarted integration service; failed messages reprocessed.", "High"),
        (["{app} to {target} calls failing with timeout",
          "{target} not responding to {app} in time",
          "Timeouts on outbound calls from {app} to {target}",
          "{app} gets read timeout from {target}"],
         "Firewall rule restored for gateway endpoint.", "High"),
        (["Message queue backlog for {app} interface growing",
          "{app} MQ queue depth keeps increasing",
          "Thousands of messages stuck in {app} queue",
          "{app} JMS queue not being consumed"],
         "Consumer service restarted; backlog cleared.", "Medium"),
        (["SSL certificate expired on {app} API endpoint",
          "{app} API calls failing with certificate error",
          "Handshake failure between {app} and {target}",
          "{target} rejects {app} connection, cert expired"],
         "Certificate renewed and deployed on endpoint.", "High"),
        (["{app} receiving 401 unauthorized from {target}",
          "API token for {target} rejected by {app}",
          "{app} integration auth failing, invalid client secret",
          "{target} returns 401 for all {app} calls"],
         "API client secret rotated and updated in config.", "High"),
        (["Webhook from {target} not received in {app}",
          "{app} not getting callbacks from {target}",
          "{target} notifications missing in {app}",
          "callback endpoint of {app} not hit by {target}"],
         "Webhook URL re-registered with provider.", "Medium"),
        (["JSON parse error in {app} when processing {target} response",
          "{app} cannot read the payload from {target}, schema mismatch",
          "{target} changed response format, {app} mapping fails",
          "unexpected field in {target} message breaks {app} parser"],
         "Mapping updated for new response schema.", "Medium"),
        (["Rate limit exceeded on {target} API called by {app}",
          "{target} returning 429 too many requests to {app}",
          "{app} throttled by {target}",
          "{app} calls to {target} blocked by quota"],
         "Retry with backoff configured; quota increase requested.", "Medium"),
        (["File transfer from {app} to {target} failed on SFTP",
          "SFTP upload from {app} rejected",
          "{app} outbound file not delivered to {target}",
          "MFT transfer for {app} interface failing"],
         "SFTP host key updated; transfer re-triggered.", "Medium"),
    ]),
    "Application Error": ("App Support L2", [
        (["{app} throwing NullPointerException when clicking submit",
          "NullPointerException in {app} on submit",
          "{app} submit crashes with null pointer error",
          "java.lang.NullPointerException shown by {app}"],
         "Hotfix deployed to handle empty field.", "Medium"),
        (["Error 'something went wrong' on {app} checkout page",
          "{app} shows generic 'oops something went wrong'",
          "Unexpected error message on {app} payment step",
          "{app} page displays 'an error occurred, try again later'"],
         "Corrupt cache cleared; issue resolved.", "Medium"),
        (["{app} upload feature not working after last release",
          "Cannot upload attachments in {app} since update",
          "{app} file upload button does nothing",
          "attachment upload in {app} fails after deployment"],
         "Rolled back faulty release; fix planned.", "Low"),
        (["{app} page crashes with HTTP 500 internal server error",
          "{app} returns 500 error on opening a request",
          "Internal server error in {app} when viewing details",
          "{app} blank page with error 500"],
         "Missing config property added after deployment; app restarted.", "Medium"),
        (["Button greyed out in {app}, cannot approve requests",
          "{app} approve button disabled for approvers",
          "Cannot click approve in {app} workflow",
          "{app} approval action missing from screen"],
         "Workflow state corrected; UI rule fixed.", "Low"),
        (["{app} PDF export generates corrupted file",
          "Downloaded PDF from {app} will not open",
          "{app} print to PDF gives blank document",
          "{app} export to excel produces broken file"],
         "Export library updated to patched version.", "Low"),
        (["Validation error in {app} for {field} although value is correct",
          "{app} rejects valid {field}",
          "{app} form says {field} invalid",
          "cannot save form in {app}, {field} validation wrong"],
         "Validation regex corrected in latest patch.", "Low"),
        (["{app} mobile app crashes on startup",
          "{app} app closes immediately after opening",
          "{app} on phone force-closes on launch",
          "users cannot open {app} on Android after update"],
         "Hotfix build published to app store.", "Medium"),
        (["Email notifications from {app} not being sent",
          "{app} not sending alert emails",
          "No notification mails from {app} since {time}",
          "{app} approval emails not reaching users"],
         "Mail queue restarted; SMTP relay credentials updated.", "Medium"),
    ]),
    "Data Issue": ("App Support L1", [
        (["Wrong amount shown for invoice in {app}",
          "Invoice total incorrect in {app}",
          "{app} displaying wrong invoice value",
          "amount on invoice in {app} does not match order"],
         "Data corrected via approved script.", "Low"),
        (["Duplicate customer records appearing in {app}",
          "Same customer created twice in {app}",
          "{app} has duplicate entries for one customer",
          "duplicate accounts found in {app}"],
         "Duplicates merged; validation rule added.", "Low"),
        (["{app} report missing yesterday's data",
          "Yesterday's transactions not in {app} report",
          "{app} report shows no data for previous day",
          "data gap in {app} report for last business day"],
         "Data load re-run for missing date.", "Medium"),
        (["Customer {field} wrong in {app} after update",
          "{app} shows old {field} for customer",
          "{field} not updated in {app} even after change",
          "incorrect {field} stored in {app}"],
         "Record updated and sync job re-run.", "Low"),
        (["Stock quantity mismatch between {app} and warehouse",
          "{app} inventory count does not match physical stock",
          "Inventory levels wrong in {app}",
          "{app} shows negative stock for items"],
         "Stock adjusted after reconciliation.", "Medium"),
        (["Employee salary calculated incorrectly in {app}",
          "{app} payslip shows wrong deductions",
          "Overtime missing from payroll in {app}",
          "{app} computed wrong allowance amount"],
         "Payroll rule corrected and affected payslips recalculated.", "High"),
        (["Order status not updating in {app}",
          "{app} order stuck in pending though shipped",
          "{app} shows wrong order status",
          "order still shows open in {app} after delivery"],
         "Status sync job re-run; stuck orders updated.", "Low"),
        (["Currency conversion wrong in {app}",
          "{app} uses old exchange rate",
          "FX rates not updated in {app} today",
          "amounts in {app} converted with yesterday's rate"],
         "Exchange rate feed reloaded for the day.", "Medium"),
        (["Records missing after migration in {app}",
          "{app} lost some historical records after upgrade",
          "Old transactions not visible in {app} after migration",
          "data from before migration not showing in {app}"],
         "Missing records re-imported from migration backup.", "Medium"),
    ]),
}
# Categories whose incidents are sometimes handled by Infrastructure
INFRA_SHARE = {"Performance/Slowness": 0.25, "Integration/API Error": 0.15, "Database Error": 0.05}

# Informal ways real users write. Empty strings make "plain" tickets the most common.
PREFIXES = ["", "", "", "", "", "", "urgent: ", "URGENT - ", "hi team, ", "pls check - ",
            "FYI ", "hello, ", "Issue: ", "critical: ", "need help - "]
SUFFIXES = ["", "", "", "", "", "", " asap", " pls help", " since {time}",
            " for multiple users", " for all users in {site}", " in {env}",
            " - kindly check", " - business impacted", " for one user only"]

URGENT_WORDS = ("urgent", "asap", "critical", "business impacted")
HIGH_IMPACT_WORDS = ("multiple users", "all users")
LOW_IMPACT_WORDS = ("one user only",)

# ITIL priority matrix: (impact, urgency) -> priority
PRIORITY = {("High", "High"): "P1", ("High", "Medium"): "P2", ("Medium", "High"): "P2",
            ("High", "Low"): "P3", ("Medium", "Medium"): "P3", ("Low", "High"): "P3",
            ("Medium", "Low"): "P4", ("Low", "Medium"): "P4", ("Low", "Low"): "P4"}

LEVELS = ["Low", "Medium", "High"]


def make_typo(text):
    """Swap two neighbouring letters once, like a quick typing mistake."""
    if len(text) < 10 or random.random() > 0.15:
        return text
    i = random.randint(1, len(text) - 3)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def shift(level, step):
    """Move a level up or down one step, staying within Low..High."""
    return LEVELS[max(0, min(2, LEVELS.index(level) + step))]


def fill(template):
    """Fill every {blank} with a random value (unused blanks are ignored)."""
    return template.format(app=random.choice(APPS), job=random.choice(JOBS),
                           secs=random.choice([10, 20, 30, 45, 60, 90]),
                           site=random.choice(SITES), env=random.choice(ENVS),
                           browser=random.choice(BROWSERS), code=random.choice(ORA),
                           http=random.choice(HTTP), table=random.choice(TABLES),
                           field=random.choice(FIELDS), target=random.choice(TARGETS),
                           time=random.choice(TIMES))


def make_incident(n):
    category = random.choice(list(SCENARIOS))
    team, scenarios = SCENARIOS[category]
    s_idx = random.randrange(len(scenarios))
    wordings, resolution, impact = scenarios[s_idx]
    w_idx = random.randrange(len(wordings))
    if random.random() < INFRA_SHARE.get(category, 0):
        team = "Infrastructure Team"

    prefix, suffix = random.choice(PREFIXES), fill(random.choice(SUFFIXES))
    short = fill(wordings[w_idx])
    text = make_typo(prefix + short + suffix)

    # Priority follows clues in the text, as it does in real triage
    clues = (prefix + suffix).lower()
    if any(w in clues for w in HIGH_IMPACT_WORDS):
        impact = shift(impact, +1)                 # more people affected -> higher impact
    if any(w in clues for w in LOW_IMPACT_WORDS):
        impact = shift(impact, -1)                 # single user -> lower impact
    if any(w in clues for w in URGENT_WORDS):
        urgency = "High"
    else:
        urgency = random.choices(LEVELS, weights=[0.50, 0.42, 0.08])[0]
    if random.random() < 0.10:                     # 10% noise: analysts don't always agree
        impact = random.choice(LEVELS)

    return {"ticket_id": f"INC{100000 + n}", "short_description": text,
            "category": category, "impact": impact, "urgency": urgency,
            "priority": PRIORITY[(impact, urgency)], "assignment_group": team,
            "resolution_notes": resolution,
            "scenario_id": f"{category}#{s_idx:02d}",
            "template_id": f"{category}#{s_idx:02d}#{w_idx}"}


if __name__ == "__main__":
    df = pd.DataFrame([make_incident(n) for n in range(N_INCIDENTS)])
    out = ROOT / "data/synthetic/synthetic_incidents.csv"
    df.to_csv(out, index=False)
    n_templates = sum(len(w) for _, sc in SCENARIOS.values() for w, _, _ in sc)
    print(f"{len(df):,} incidents from {n_templates} wordings -> {out}\n")
    print(df["category"].value_counts(), df["priority"].value_counts(normalize=True).round(3),
          df["assignment_group"].value_counts(), sep="\n\n")
