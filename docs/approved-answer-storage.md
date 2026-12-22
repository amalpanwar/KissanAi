# Approved answer storage

KisaanAI stores approved answers in SQLite. The optional Azure Table or Blob mirror stops
accepting reads and writes at **00:00 IST on 3 January 2027**. SQLite continues
working after that time. The Azure mirror is disabled by default and never creates
a storage account or table.

## Free storage on your own computer

Run the app on a computer you control and place the database on its persistent
disk. Set `KISAANAI_SQLITE_PATH` to an absolute path before starting the app.
Keep the disk and backups private. The database also contains account and feedback
data, so treat it as sensitive. Hosting on your own computer requires that it
remain available to users.

Streamlit Community Cloud does not guarantee persistence of local files. If you
continue hosting there, use **Account > Approved answer storage** as an
administrator to download the approved-answer JSON backup. Restore it through
the same panel after a restart. The backup contains approved answers, references,
and guide passages, and can contain sensitive text. Keep it private.

For a small, reviewed set of non-sensitive answers, you can place the downloaded
JSON at `data/approved_answers_seed.json` in the deployed repository. The app
loads unexpired entries into SQLite on startup. Review the file before committing
it, especially if the repository is public. New feedback still needs a backup
or an updated seed to survive loss of the local file.

## Optional Azure mirror before the cutoff

Use this only if you already have a suitable Azure Storage account and have
confirmed your subscription's credit and spending rules. Storage is metered.
The Translator F0 key cannot access Storage. Create the table
`KisaanApprovedAnswers` in that account and set these values in Streamlit secrets.

```toml
KISAANAI_AZURE_APPROVED_CACHE = "1"
AZURE_APPROVED_CACHE_CONNECTION_STRING = "<storage connection string>"
AZURE_APPROVED_CACHE_TABLE = "KisaanApprovedAnswers"
```

Store credentials in secrets, never in Git. The app mirrors new approved answers
to the table and syncs the approved partition into SQLite while the mirror is
active. SQLite remains available if Azure is unavailable. The admin panel can
also request a sync before downloading a backup. Confirm the backup includes
the answers you need before the cutoff.

The cutoff stops new application requests to Azure Storage and Azure Translator. Azure may still charge for
an existing storage account or other resources. After checking your backup,
remove the dedicated cache resources in Azure before your credit expires.
Check whether the account contains other data before deleting it. The app does
not delete Azure resources or enforce an Azure spending limit. If you have no
existing storage account or cannot ensure credit coverage, leave the mirror
disabled and use SQLite from the start.


## Use an existing Premium Block Blob account

Premium BlockBlobStorage does not support Tables. Create a private container
named `kisaan-approved-answers` in the existing account under **Data storage >
Containers**. Leave anonymous access disabled. Copy its storage connection
string from **Security + networking > Access keys** into Streamlit secrets:

```toml
KISAANAI_AZURE_APPROVED_CACHE = "1"
KISAANAI_AZURE_CACHE_BACKEND = "blob"
AZURE_APPROVED_CACHE_CONNECTION_STRING = "<storage connection string>"
AZURE_APPROVED_CACHE_CONTAINER = "kisaan-approved-answers"
```

Each approved answer is stored as `approved-v1/<sha256>.json` in the container.
The app reads and writes only within that prefix. It syncs records to SQLite
using the same validation and cutoff as the Table backend. The default backend
remains `table` for existing deployments. Switching to Blob does not copy any
existing table records. Sync and export a backup first if you have any.

Blob capacity and transactions are metered. Premium accounts can incur costs
even when the app stops using them. The app does not delete the container or
account. Export and verify the SQLite backup before the cutoff. If Streamlit
Cloud loses its local disk, restore that backup through the admin panel.


## Azure cutoff and billing

At 00:00 IST on 3 January 2027 the application stops starting Azure
Storage and Azure Translator requests. Translation can still use the
configured Sarvam or local IndicTrans2 fallback. Requests already in flight
may finish. SQLite remains available on its local disk.

This does not delete or stop Azure resources, cancel a subscription, or
enforce a spending cap. Storage capacity and other resources may continue
to be billed. Before the cutoff, sync and export approved answers, verify
the backup, and restore it to persistent storage if needed. Streamlit
Community Cloud local files can be lost on restart. After verifying that
nothing else uses the resources, delete the dedicated Azure storage account
and any other billable resources you no longer need in the Azure portal.
Check Cost Management for remaining charges. The app does not delete data
or resources automatically.
