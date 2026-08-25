# Accounts and access

## Seats and pricing
The Team plan includes 5 seats. Extra seats cost 12 USD per seat per month. Seats are counted
by active members, not by invitations. Removing a member frees the seat immediately.

## Roles
Fluxo has three roles: Owner, Admin and Member. Only the Owner can delete a workspace or
transfer ownership. Admins manage members, integrations and billing. Members can read and
write data but cannot change workspace settings.

## Password reset and SSO
Password resets are sent to the registered email and the link expires after 60 minutes. On
workspaces with SAML SSO enabled, password login is disabled entirely and reset links are
not sent; users must authenticate through the identity provider.

## Deleting a workspace
Only the Owner can delete a workspace. Deletion is soft for 30 days, during which the Owner
can restore it from Settings, Workspace, Restore. After 30 days the data is purged and
cannot be recovered.
