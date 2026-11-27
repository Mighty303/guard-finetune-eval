# Browser behavior

After creating a pull request, open its URL in the macOS default browser with
`/usr/bin/open <pull-request-url>`. Do not open pull requests in cmux's browser.

# Pull request metadata

After creating a pull request, inspect the repository's available labels and
recent labeling conventions. Apply only labels that accurately match the
change, then assign the pull request to the authenticated GitHub user.

# UI evidence

Every pull request that changes the UI must include at least one embedded
screenshot in its description showing the changed behavior. Capture the final
implementation and inspect the image before attaching it. Include desktop and
mobile evidence when responsive behavior is affected. State whether the capture
uses live data, saved data, or test fixtures. Store repository-backed images in
`docs/pr-evidence/` and use a commit-pinned image URL in the PR description.
Passing browser tests or saying the layout was inspected does not replace the
required screenshot evidence.
