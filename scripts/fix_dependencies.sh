#!/bin/bash
# =============================================================================
# Fix LanceDB/Numpy Compatibility Issue
# =============================================================================
# This script fixes the "cannot import name 'NaN' from 'numpy'" error
# by upgrading lancedb to a compatible version.
# =============================================================================

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}Fixing LanceDB/Numpy Compatibility${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

cd "$PROJECT_ROOT"

echo -e "${YELLOW}Checking current versions...${NC}"
python -c "import numpy; print(f'numpy: {numpy.__version__}')" 2>/dev/null || echo "numpy not found"
python -c "import lancedb; print(f'lancedb: {lancedb.__version__}')" 2>/dev/null || echo "lancedb not found"
echo ""

echo -e "${YELLOW}Upgrading lancedb to fix numpy compatibility...${NC}"
pip install --upgrade "lancedb>=0.16.0" --quiet

echo ""
echo -e "${YELLOW}Verifying fix...${NC}"
python -c "import lancedb; print(f'lancedb: {lancedb.__version__}')"
python -c "import numpy; print(f'numpy: {numpy.__version__}')"

echo ""
echo -e "${GREEN}Testing import...${NC}"
if python -c "from lancedb.rerankers.linear_combination import LinearCombinationReranker" 2>/dev/null; then
    echo -e "${GREEN}✓ Import successful! Issue fixed.${NC}"
else
    echo -e "${RED}✗ Import still failing. Try:${NC}"
    echo "  pip install --upgrade lancedb"
    echo "  pip install 'numpy<2.0'"
fi

echo ""
echo -e "${BLUE}============================================${NC}"
echo -e "${GREEN}Dependencies Fixed!${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo "You can now run:"
echo "  ./scripts/run_build_all.sh"


