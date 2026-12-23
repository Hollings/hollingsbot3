# Stateful workflow review

Use this inventory to scope reviews to the workflows a diff changes. Most flows
need a clear owner and a few invariants, not a state-machine library.

| Workflow | Source of truth / owner | Review boundary |
| --- | --- | --- |
| Orange Pi deployment | Deployment script and last healthy revision | Build failure must leave the previous code running; failed startup must retry on the next timer tick even if checkout already matches remote. Record success after readiness. |
| Restart command | Restart owner and persisted cooldown | Concurrent calls cannot schedule overlapping restarts. Fallback must restart the supervisor rather than merely kill its child. |
| Channel clear | SQLite channel clear watermark | Cutoff only advances. In-memory history, backfill, recall, and summarization must respect it. Late provider output cannot restore cleared context. |
| Chat reply | Coordinator and active generation registration | Ownership lasts through delivery, including typing delays. Cancel/clear must stop unsent output. A visible partial reply must not trigger another bot's fallback. |
| Temporary bot reply | Reply reservation, active webhook ownership, persisted remaining count | Opening and normal replies obey the same cancellation/refund rules. Reaper cannot delete an in-flight webhook. Failed cleanup remains retryable. |
| Jev or Relic visit | Persisted explicit visits in `jev_visits`, plus current in-memory visit identity | Only confirmed visit posts consume replies. Relic cameos last two confirmed replies including the opener and end on restart or unconfirmed opening send. Jev cameos remain single replies. A manual visit supersedes a cameo. An older visit cannot spend or delete a replacement's replies. Relic never automatically retries a provider call. A crash after Discord delivery but before the count commits can leave an extra explicit reply after restart. |
| Image request | SQLite budget reservations, request owner, separately identified provider attempts, delivery accounting | Admission reserves the whole batch atomically; no user lock spans provider I/O. Delivery consumes its reservation and debits in one transaction. Failure/cancellation releases only that request's remaining holds. Expired holds cannot authorize a late send. Replay cannot debit a delivered variant twice. |
| Summary generation | Cached messages, clear cutoff, conditional summary insertion | Check cutoff before provider call and when saving its result. Group boundaries restart after clear. Legacy recall summaries without provenance must not reintroduce cleared context. |
| Starboard | Discord reactions and copy creation time, SQLite log of source and copy IDs | Serialize events per source. Post immediately and log only acknowledged sends. Remove the copy if the last human reaction disappears within 60 seconds. Forget it only after successful deletion or 404. Recover the latest 2,048 mappings on startup without extending deadlines. Events missed while offline are not replayed. A crash between a Discord operation and its log update can leave an untracked or stale copy ID. |
| Reply-chain GIF | Current Discord chain and upload limit | Re-read attachments before reuse. Cache only rendered bytes and indexed pixels for reuse within ten minutes. A restart discards the cache. Each request owns its own send. |

## Questions for an affected workflow

1. Who owns the operation from admission through its last external effect?
2. Which state survives restart, and which fields can disagree?
3. At each await or durable write, what happens on cancellation, crash, or timeout?
4. Can a retry, duplicate event, or stale completion repeat an external effect?
5. Does failure remain eligible for recovery, or silently become success/terminal?
6. Does a test reproduce the sequence and assert user-visible output/accounting?

High-value examples are: failed deploy then another timer tick at the same SHA;
clear at a newer message then an older message and restart; clear while a provider
is running; cancel after provider completion but before Discord send; a failed
SVG generation causing neither a success reaction nor a quota debit; and a
delivered first image followed by failure on the next variant.

Use fake external clients and temporary databases. Use events/barriers for races
rather than sleeps. Existing pytest coverage under `tests/` runs in CI and the
pre-commit/pre-push hooks. Linux CI also exercises shell deployment tests; local
Windows runs may need Git Bash for these. An ordinary review should inspect only
affected flows; a periodic broad audit can use parallel reviewers when requested.

## Scope and limits

Zoom-in targeting runs after request claim and budget reservation. Jev sees a
padded preview, and only the native-resolution crop goes to the edit worker.
An invalid location or cancelled lookup releases the hold through request
cleanup. A replay cannot start a second lookup for the same Discord message.
The delivered attachment filename carries the zoom direction, source digest
and optional crop coordinates. GIF assembly reads these without a second
write or provider request. A mismatched source falls back to an ordinary cut.

A zoom multiplier reserves all levels under the original Discord request.
Each level starts only after the preceding reply is acknowledged and settled.
It uses the uploaded bytes after compression for both editing and GIF matching.
If a send times out, the bot stops the chain and releases unused holds.
Restart recovery and replay never regenerate or resend the unfinished levels.

For `gif` and `vid`, Discord reply history owns the chain. The bot reads it
again before checking its format-specific cache. A single video worker streams
frames into FFmpeg. Only a finished file within the upload limit can be sent.
An ambiguous upload timeout never triggers a second send. These commands
have no durable queue or charge. A fresh command can render again after restart.

Replicate prediction responses may contain `version: null`. The image client
normalizes this unavailable metadata before SDK validation on create and polling;
it never resubmits the paid POST to recover a parsing error. Other schema errors
mean outcome unknown and must not launch a paid fallback. Regression tests use
the real SDK with a fake HTTP transport and assert one POST across polling.
Signed output URLs are fetched with an unauthenticated download client, not the
SDK API client: an Authorization header conflicts with R2 query signatures.
Retrying a download must never resubmit the image generation.

Prediction creation explicitly retries HTTP 500 with the detail "An unexpected
error occurred" (including the provider's "ocurred" typo), at most twice after
2 and 5 seconds. This user-requested policy accepts possible duplicate provider
work: a 500 does not guarantee the first submission had no effect. Retry the
creation HTTP call only, never a whole run after polling or output failure.
Cancellation interrupts backoff; exhausted retries remain outcome unknown, with
no paid fallback. Transport failures, timeouts, moderation and other errors do
not use this retry policy. Tests assert submission counts and cancellation.

Image requests from the same user may run concurrently, subject to worker capacity.
A slow provider previously held the user's lock across generation and delivery,
silently blocking their next request even after redeeming credits. Short SQLite
transactions now reserve available funds before dispatch; holds are shown in
`!usage`, and only acknowledged deliveries become charges. A batch is admitted
all-or-nothing, while each delivered variant settles independently.

Reservations expire after 15 minutes, longer than the worker timeout. Startup
recovery and subsequent budget reads/admissions reclaim expired holds and mark
unfinished jobs as outcome unknown. A crash between claiming a request and
reserving funds spends nothing; persisted request IDs prevent replay. A crash
after Discord accepts a send but before settlement remains an unknown outcome,
with no automatic resend or debit. Worker capacity still limits simultaneous
provider calls; it is independent of budget admission.

The opt-in `$$$$` art-direction pass runs after request claiming and budget
reservation, before image dispatch. It uses one bounded text call for the batch;
invalid output or timeout falls back to the original prompts without retrying.
Cancellation propagates to the text call and releases the request's holds;
replayed Discord events cannot repeat the preprocessing call. Original prompts
remain in the request record and captions. The rewritten prompts are sent only
to the image provider, and are not yet persisted for exact reproduction.

Jev Builder is disabled and excluded from this remediation. Do not enable it as
part of a main-bot deployment. Its data is preserved for a future explicit resume.

Do not claim exactly-once delivery across Discord and SQLite: Discord may accept
a send before the client observes its result. Keep unknown outcomes distinct from
definite failure, and do not blindly issue a paid fallback on an unknown outcome.

The dormant legacy tool parser, offline experiments, and simple request-local
pipelines do not warrant a generic lifecycle framework. Broaden their design only
when they become active workflows or a concrete failure warrants it.
