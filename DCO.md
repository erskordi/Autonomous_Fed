# Developer Certificate of Origin

Every commit in this repository is signed off under the Developer Certificate of Origin,
version 1.1. The certificate is a short statement, maintained by the Linux Foundation, in
which the person making a commit confirms that they have the right to submit the work under
the project's licence. Its full and authoritative text is at
<https://developercertificate.org/>. This file explains how the project uses it and does not
restate it.

## What a sign-off means here

By signing off a commit you confirm, in the certificate's terms, that:

- you wrote the change, or you have the right to submit it;
- it can be distributed under the MIT License that covers this repository;
- you understand that the commit and your sign-off are public and kept indefinitely.

For this project it carries one more assurance. The work is University of Miami research,
so a sign-off also says that nothing in the commit is held back by an agreement the
University or a co-author has not seen: no code copied from a source with an incompatible
licence, and no data that may not be redistributed.

## How to sign off

Add the sign-off line to each commit with the `-s` flag:

```bash
git commit -s -m "Describe the change"
```

Git appends a line of this form, using the name and email of your Git configuration:

```text
Signed-off-by: Your Name <your.email@miami.edu>
```

Use your real name. To sign off a commit you have already made, run
`git commit --amend -s`; for several commits, `git rebase --signoff <base>`.

## Who this applies to

Only the three authors listed in `AUTHORS.md` commit to this repository, so the sign-off is
their record. Pull requests from anyone else are not merged, signed off or not; see
`CONTRIBUTING.md`.
