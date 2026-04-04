#!/bin/bash
# Tag log files with their best equilibrium welfare value

find /home/varshith/Files/PEx2_PSRO/results -name "output*.log" | while read logfile; do
    # Skip if already tagged
    if [[ "$logfile" == *"_f:"* ]]; then
        continue
    fi

    # Try Best Equilibrium first
    best=$(grep "Best Equilibrium Social Welfare:" "$logfile" 2>/dev/null | tail -1 | grep -oP '[\d.]+(?= \()')

    # Fallback: Final Equilibrium
    if [ -z "$best" ]; then
        best=$(grep "Final Equilibrium Social Welfare:" "$logfile" 2>/dev/null | tail -1 | grep -oP '[\d.]+$')
    fi

    # Fallback: last Equilibrium Social Welfare line
    if [ -z "$best" ]; then
        best=$(grep "Equilibrium Social Welfare:" "$logfile" 2>/dev/null | tail -1 | grep -oP '[\d.]+$')
    fi

    # Skip if no welfare value found
    if [ -z "$best" ]; then
        continue
    fi

    newname="${logfile%.log}_f:${best}.log"
    mv "$logfile" "$newname"
    echo "Tagged: $(basename "$newname")"
done
