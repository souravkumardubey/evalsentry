# Renders docs/demo/demo.gif. Run through the Demo workflow, or locally with vhs:
#   docs/demo/setup.sh /tmp/evalsentry-demo && vhs docs/demo/demo.tape
Output docs/demo/demo.gif

Set Shell "bash"
Set FontSize 15
Set Width 1100
Set Height 640
Set Padding 24
Set Theme "GitHub Dark"
Set TypingSpeed 35ms

Hide
Type "cd /tmp/evalsentry-demo && clear" Enter
Sleep 500ms
Show

Type "# main: the support bot passes every eval, 10 samples per test" Enter
Type "evalsentry runs" Enter
Sleep 2.5s

Type "# a PR makes the refund reply vaguer..." Enter
Type "git checkout -q -b vague-refund" Enter
Type "sed -i 's/within 5 business days/as soon as possible/' support_bot.py" Enter
Type "git commit -qam 'vague refund reply' && evalsentry run -n 10 > /dev/null" Enter
Sleep 1.5s

Type "# ...is it a real regression or LLM noise?" Enter
Type "evalsentry compare main HEAD" Enter
Sleep 6s
