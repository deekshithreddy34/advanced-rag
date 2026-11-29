"""Seed the user used by the demo API.

Revision ID: 6afed7ce1301
Revises: 18073349349f
"""

from alembic import op

revision = "6afed7ce1301"
down_revision = "18073349349f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        INSERT INTO users (id, email, name)
        VALUES ('11111111-1111-4111-8111-111111111111',
                'advanced-rag-demo@example.invalid', 'Demo User')
        ON CONFLICT (id) DO NOTHING
        """
    )


def downgrade() -> None:
    # Keep the user so downgrading cannot cascade-delete demo data.
    pass
